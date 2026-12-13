"""Local file A/B. Requires existing K and V captures. No network or migration."""
import argparse
import hashlib
import json
import platform
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

M = 1 << 20
ROW = 2048
PIN = 32  # one binary SHA-256, including for native measurements


def sha(data):
    return hashlib.sha256(data).hexdigest()


def trials(old, new, folder, ty, repeat):
    def capture(kind):
        with (folder / f"cache_{kind}_l0_s0.{ty}le").open("rb") as f:
            data = f.read(2 * M)
        if len(data) != 2 * M:
            raise ValueError("need 2 MiB per capture")
        return data

    k, v = capture("k"), capture("v")
    base = k[:M]
    ident = dict(runtime="capture", kv_layout="le", position_semantics="absolute",
                 model_sha256=sha(b"benchmark fixture"))
    samples = {}
    results = {"k_sha256": sha(k), "v_sha256": sha(v)}

    def record(key, value):
        samples.setdefault(key, []).append(value)

    def cli(exe, *args):
        start = time.perf_counter_ns()
        proc = subprocess.run([exe, "checkpoint", *args], cwd=d, check=True,
                              stdout=subprocess.PIPE, text=True)
        return proc.stdout.strip(), (time.perf_counter_ns() - start) / 1e6

    def save(name, value):
        (d / name).write_bytes(value if isinstance(value, bytes) else json.dumps(value).encode())

    def layout(n, block=M, offset=0):
        return dict(version=1, identity=ident, spans=[
            dict(name="k", first_token=offset + i // ROW, token_count=min(block, n-i) // ROW,
                 len=min(block, n-i), dtype=ty) for i in range(0, n, block)])

    def store_bytes():
        return sum(x.stat().st_size for x in (d / "store").iterdir() if x.is_file())

    def verify(name, raw):
        if (d / name).read_bytes() != raw:
            raise RuntimeError(f"non-exact {folder} {ty} {name}")

    cases = [
        ("cold", base, M, 0), ("same", base, M, 0),
        ("repartition", base, M//2, 0),
        ("shift", k[ROW:M+ROW], M, 1),
        ("append", k[:M+32*ROW], M//2, 0),
        ("insert", base[:M//2]+v[:ROW]+base[M//2:], M//2, 0),
        ("unrelated", v[:M], M, 0),
    ]
    for trial in range(repeat):
        for index, (case, raw, block, offset) in enumerate(cases):
            with tempfile.TemporaryDirectory() as temp:
                d = Path(temp)
                save("id", ident)
                save("l", layout(len(raw), block, offset))
                save("raw", raw)
                if case != "cold":
                    save("b", base)
                    save("bl", layout(M))
                    prev, _ = cli(old, "pack", "bl", "b", "store", "bm")
                    prior, _ = cli(new, "portable", "pack", "bl", "b", "bb")
                    initial = store_bytes()
                for which in (["old", "new"] if (trial+index) % 2 else ["new", "old"]):
                    if which == "old":
                        if case == "cold":
                            pin, enc = cli(old, "pack", "l", "raw", "store", "m")
                            initial = 0
                        else:
                            pin, enc = cli(old, "pack-delta", "l", "raw", "store", "m", "bm", prev)
                        size = store_bytes()-initial+(d/"m").stat().st_size
                        _, dec = cli(old, "restore", "m", pin, "id", "store", which)
                    else:
                        flags = [] if case == "cold" else ["--base", "bb", prior]
                        pin, enc = cli(new, "portable", "pack", "l", "raw", "bundle", *flags)
                        size = (d/"bundle").stat().st_size
                        _, dec = cli(new, "portable", "restore", "bundle", pin, which, *flags)
                    verify(which, raw)
                    prefix = case+"."+which
                    record(prefix+".bytes", size+PIN)
                    record(prefix+".pack_ms", enc)
                    record(prefix+".restore_ms", dec)
                if case != "cold":
                    continue
                save("patch", b"\x00\x80")
                save("pl", {"version": 1, "identity": ident, "spans": [
                    dict(name="patch", first_token=0, token_count=1, len=2, dtype=ty)]})
                patch, _ = cli(new, "portable", "pack", "pl", "patch", "p")
                save("parts", [dict(source=0, first=0, end=250000),
                               dict(source=1, first=0, end=1),
                               dict(source=0, first=250001, end=M//2)])
                report, t = cli(new, "portable", "edit", "l", "parts", "edited", "bundle",
                                sha((d/"bundle").read_bytes()), "p", patch)
                report = json.loads(report)
                record("edit.ms", t)
                record("edit.decoded", report["work"]["decoded_bytes"])
                cli(new, "portable", "restore", "edited", report["sha256"], "done")
                verify("done", base[:500000]+b"\x00\x80"+base[500002:])
                pin, t = cli(new, "portable", "progressive", "encode", ty, "raw", "pg")
                record("pg.pack_ms", t)
                record("pg.bytes", (d/"pg").stat().st_size+PIN)
                info, _ = cli(new, "portable", "progressive", "inspect", "pg", pin, "1")
                record("pg.first_bytes", json.loads(info)["bytes_read"]+PIN)
                _, t = cli(new, "portable", "progressive", "restore", "pg", pin, "exact")
                verify("exact", raw)
                record("pg.restore_ms", t)
                cli(new, "portable", "proof", "keygen", "secret")
                root, t = cli(new, "portable", "proof", "create", "bundle",
                              sha((d/"bundle").read_bytes()), "17", "2065", "proof", "secret")
                record("proof.create_ms", t)
                record("proof.bytes", (d/"proof").stat().st_size+PIN)
                save("candidate", raw[34:4130])
                _, t = cli(new, "portable", "proof", "verify", "proof", root, "17", "2065", "candidate")
                record("proof.verify_ms", t)
                for codec in ["indexed", "dense", "size", "balanced"]:
                    if codec in ("indexed", "dense"):
                        _, t = cli(old, "native", "encode", ty, "raw", codec,
                                   "--"+("dense-" if codec == "dense" else "")+"indexed-sub-blocks")
                    else:
                        flags = ["--random-access-granularity", "4096"] if codec == "balanced" else []
                        report, t = cli(new, "portable", "optimise", ty, "raw", codec,
                                        "--optimise", codec, *flags)
                        results[codec+"_last_profile"] = json.loads(report)
                    record(codec+".pack_ms", t)
                    record(codec+".bytes", (d/codec).stat().st_size+PIN)
                    _, t = cli(old, "native", "decode", codec, codec+".out")
                    verify(codec+".out", raw)
                    record(codec+".restore_ms", t)
    results["measurements"] = {k: [round(n, 4) for n in
                                   (min(xs), statistics.median(xs), max(xs))]
                               for k, xs in samples.items()}
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("baseline", type=Path)
    p.add_argument("candidate", type=Path)
    p.add_argument("captures", type=Path)
    p.add_argument("--repeat", type=int, default=5)
    p.add_argument("--prefixes", nargs="+", default=["doc", "phi"])
    a = p.parse_args()
    if a.repeat < 1:
        p.error("repeat must be positive")
    result = dict(repeat=a.repeat, host=platform.machine(), os=platform.system(),
                  columns=["min", "median", "max"], baseline=sha(a.baseline.read_bytes()),
                  candidate=sha(a.candidate.read_bytes()))
    for prefix in a.prefixes:
        for ty in ["f16", "bf16"]:
            name = prefix+"-"+ty
            result[name] = trials(a.baseline.resolve(), a.candidate.resolve(),
                                  a.captures/name, ty, a.repeat)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
