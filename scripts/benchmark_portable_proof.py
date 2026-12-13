"""Measure large proof generation, checking serial and candidate output."""
import argparse
import json
import subprocess
import tempfile
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("serial", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    times = {"serial": [], "candidate": []}
    with tempfile.TemporaryDirectory() as temp:
        directory = Path(temp)

        def run(binary, *params):
            return subprocess.check_output(
                [binary.resolve(), "checkpoint", "portable", *params],
                text=True, cwd=temp).strip()

        with (directory / "raw").open("wb") as output:
            output.truncate(64 << 20)
        layout = dict(version=1, identity=dict(runtime="test", kv_layout="test",
                                               position_semantics="test", model_sha256="0"*64),
                      spans=[dict(name="x", dtype="bf16", len=1 << 20,
                                  first_token=i, token_count=1) for i in range(64)])
        (directory / "layout").write_text(json.dumps(layout))
        (directory / "word").write_bytes(bytes(2))
        pin = run(args.candidate, "pack", "layout", "raw", "pb")
        run(args.candidate, "proof", "keygen", "secret")
        witness = None
        for i in range(5):
            for name in (list(times) if i % 2 else list(reversed(times))):
                exe = getattr(args, name)
                proof = f"{i}-{name}"
                start = time.perf_counter()
                root = run(exe, "proof", "create", "pb", pin, "1", "2", proof, "secret")
                times[name].append(round(time.perf_counter()-start, 4))
                data = (directory / proof).read_bytes()
                if witness is not None and witness != (root, data):
                    raise RuntimeError("proof changed")
                witness = root, data
                run(args.candidate, "proof", "verify", proof, root, "1", "2", "word")
        print(json.dumps(dict(seconds=times, root=root, proof_bytes=len(data)), indent=2))


if __name__ == "__main__":
    main()
