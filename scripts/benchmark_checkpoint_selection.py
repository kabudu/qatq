"""Matched checkpoint lifecycles with isolated sender and receiver stores."""
import argparse
import hashlib
import json
import math
import platform
import shutil
import statistics
import subprocess
import tempfile
import time
from pathlib import Path


def digest(data):
    return hashlib.sha256(data).hexdigest()


def measure(old, new, directory, dtype, trials, tiny):
    manifest = json.loads((directory / "manifest.json").read_text())
    k, v = [], []
    row = None
    for tensor in manifest["tensors"]:
        if tensor["stream"] != 0 or tensor["kind"] not in ("k", "v"):
            continue
        if not tiny and tensor["name"] not in ("cache_k_l0", "cache_v_l0"):
            continue
        path = directory / tensor["file"]
        if (path.parent != directory or not path.resolve().is_relative_to(directory.resolve())
                or tensor["dtype"] != dtype+"le"):
            raise ValueError("unexpected capture descriptor")
        if row is not None and row != tensor["row_bytes"]:
            raise ValueError("inconsistent row widths")
        row = tensor["row_bytes"]
        if not isinstance(row, int) or row <= 0 or row % 2:
            raise ValueError("invalid row width")
        (k if tensor["kind"] == "k" else v).append(path.read_bytes())
    if not k or not v:
        raise ValueError("missing tensor streams")
    k, v = b"".join(k), b"".join(v)
    # TinyLlama has only 72 rows per layer. Use a flat stream of captured
    # words in manifest order, preserving actual bytes and row width.
    n = min(1 << 20, (len(k)//row - 32)//2 * 2 * row)
    if n <= 0 or len(v) < n:
        raise ValueError("insufficient input")
    base = k[:n]
    identity = dict(runtime="fixture", position_semantics="absolute",
                    kv_layout="flat", model_sha256=digest(k))
    cases = {
        "cold": (base, [n], 0),
        "same": (base, [n], 0),
        "aligned_append": (k[:n+32*row], [n, 32*row], 0),
        "split_append": (k[:n+32*row], [n//2, n//2, 32*row], 0),
        "shift": (k[row:n+row], [n], 1),
        "repartition": (base, [n//2, n//2], 0),
        "insert": (base[:n//2]+v[:row]+base[n//2:], [n//2, n//2, row], 0),
        "changed": (v[:n], [n], 0),
        "edit": (bytes([base[0] ^ 1])+base[1:], [n], 0),
    }

    def layout(lengths, offset):
        spans = []
        for size in lengths:
            spans.append(dict(name="k", dtype=dtype, first_token=offset,
                              token_count=size//row, len=size))
            offset += size//row
        return json.dumps(dict(version=1, identity=identity, spans=spans)).encode()

    def cli(binary, *args):
        start = time.perf_counter_ns()
        result = subprocess.check_output([binary, "checkpoint", *args], cwd=d, text=True)
        return result.strip(), (time.perf_counter_ns()-start)/1e6

    result = dict(k_sha256=digest(k), v_sha256=digest(v), base_bytes=n, row_bytes=row)
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        (d/"id").write_text(json.dumps(identity))
        (d/"layout").write_bytes(layout([n], 0))
        (d/"raw").write_bytes(base)
        pin, _ = cli(old, "pack", "layout", "raw", "initial", "base")
        pb_pin, _ = cli(new, "portable", "pack", "layout", "raw", "base.pb")
        for name, (data, lengths, offset) in cases.items():
            (d/"layout").write_bytes(layout(lengths, offset))
            (d/"raw").write_bytes(data)
            cold = name == "cold"
            flags = [] if cold else ["--base", "base", pin]
            # Measure the explicit bundle on exactly the same layout too.
            pb_flags = [] if cold else ["--base", "base.pb", pb_pin]
            direct, _ = cli(new, "portable", "pack", "layout", "raw", "bundle", *pb_flags)
            cli(new, "portable", "restore", "bundle", direct, "check", *pb_flags)
            if (d/"check").read_bytes() != data:
                raise RuntimeError("bundle restore mismatch")
            bundle_bytes = (d/"bundle").stat().st_size + 32
            (d/"check").unlink()
            (d/"bundle").unlink()
            samples = {}
            for trial in range(trials):
                sizes = {}
                for variant in (["old", "select"] if trial % 2 else ["select", "old"]):
                    for folder in ["sender", "receiver"]:
                        if cold:
                            (d/folder).mkdir()
                        else:
                            shutil.copytree(d/"initial", d/folder)
                    if variant == "old":
                        args = ["pack" if cold else "pack-delta", "layout", "raw", "sender", "out"]
                        sha, encode = cli(old, *args, *flags[1:])
                        restore = ["restore", "out", sha, "id", "receiver", "restored"]
                    else:
                        text, encode = cli(new, "portable", "select", "layout", "raw",
                                           "sender", "out", *flags)
                        report = json.loads(text)
                        restore = ["portable", "resolve", "out", report["sha256"],
                                   "id", "receiver", "restored", *flags]
                    size = (d/"out").stat().st_size
                    for path in (d/"sender").iterdir():
                        if not (d/"receiver"/path.name).exists():
                            size += path.stat().st_size
                            shutil.copyfile(path, d/"receiver"/path.name)
                    shutil.rmtree(d/"sender")
                    _, decode = cli(old if variant == "old" else new, *restore)
                    if (d/"restored").read_bytes() != data:
                        raise RuntimeError(f"restore mismatch {name}")
                    if variant == "select" and size != report["new_bytes"]:
                        raise RuntimeError("unaccounted objects")
                    sizes[variant] = size + 32
                    for key, value in [("pack_ms", encode), ("restore_ms", decode)]:
                        samples.setdefault(variant+"_"+key, []).append(value)
                    shutil.rmtree(d/"receiver")
                    for file in ["restored", "out"]:
                        (d/file).unlink()
                if sizes["select"] > sizes["old"] or sizes["old"] != report["manifest_and_objects_bytes"]+32:
                    raise RuntimeError(f"size regression {name} {sizes} {report}")
            result[name] = dict(sizes, format=report["format"], explicit_bundle=bundle_bytes,
                                pb=report["portable_bytes"]+32 if report["portable_bytes"] else None)
            for key, times in samples.items():
                result[name][key] = [round(t, 4) for t in (
                    statistics.median(times), sorted(times)[math.ceil(.95*trials)-1], max(times))]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["old", "new", "phi_root", "tiny_root"]:
        parser.add_argument(name, type=Path)
    parser.add_argument("--trials", type=int, default=20)
    a = parser.parse_args()
    if a.trials < 1:
        parser.error("invalid trial count")
    result = dict(trials=a.trials, host=platform.machine(), os=platform.system(),
                  columns=["median", "p95", "max"], old=digest(a.old.read_bytes()),
                  new=digest(a.new.read_bytes()))
    for name in ["doc", "phi", "tiny"]:
        for dtype in ["f16", "bf16"]:
            label = name+"-"+dtype
            folder = a.tiny_root/dtype if name == "tiny" else a.phi_root/label
            result[label] = measure(a.old.resolve(), a.new.resolve(), folder, dtype,
                                    a.trials, name == "tiny")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
