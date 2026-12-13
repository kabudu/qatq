"""Independent PF02 root calculation with both word types and odd splits."""
import argparse
import hashlib
import hmac
import json
import struct
import subprocess
import tempfile
from pathlib import Path

DOMAIN = b"QATQPF02"


def sha(data):
    return hashlib.sha256(data).digest()


def text(value):
    data = value.encode("utf-8")
    return struct.pack("<I", len(data)) + data


def node(data, seed):
    if len(data) == 2:
        return sha(DOMAIN + b"\x00" + seed + data)
    n = len(data) // 4 * 2
    return sha(DOMAIN + b"\x01" + node(data[:n], sha(DOMAIN+b"\x03"+seed))
               + node(data[n:], sha(DOMAIN+b"\x04"+seed)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("qatq", type=Path)
    exe = parser.parse_args().qatq.resolve()
    with tempfile.TemporaryDirectory() as temp:
        directory = Path(temp)

        def run(*args):
            return subprocess.check_output(
                [exe, "checkpoint", "portable", *args], cwd=temp, text=True).strip()

        for dtype_id, dtype in enumerate(["f16", "bf16"], 1):
            for count in (1, 2, 3, 17, 1025, 16383):
                raw = hashlib.shake_256(dtype.encode()).digest(count * 2)
                identity = dict(model_sha256="0"*64, runtime="tést/東京",
                                position_semantics="absolute", kv_layout="flat")
                span = dict(name="a", first_token=0, token_count=1,
                            len=count*2, dtype=dtype)
                layout = dict(version=1, identity=identity, spans=[span])
                # Deliberately serialize the input in a different field order.
                (directory/"layout").write_text(json.dumps(layout, sort_keys=True))
                (directory/"raw").write_bytes(raw)
                pin = run("pack", "layout", "raw", "bundle")
                prefix = DOMAIN + struct.pack("<IB", count, dtype_id)
                identity_id = sha(b"".join(text(identity[field]) for field in (
                    "model_sha256", "runtime", "position_semantics", "kv_layout")))
                span_bytes = text("a") + struct.pack("<QQIB", 0, 1, len(raw), dtype_id)
                meta = prefix + identity_id + sha(b"\x01" + identity_id + span_bytes)
                key = bytes(range(32))  # Public test vector only.
                (directory/"key").write_bytes(key)
                seed = hmac.digest(key, meta+raw, "sha256")
                expected = sha(DOMAIN + b"\x02" + meta + node(raw, seed)).hex()
                root = run("proof", "root", "bundle", pin, "key")
                if root != expected:
                    raise ValueError(f"{dtype} {count} expected {expected}, got {root}")
                (directory/"bundle").unlink()
                print(dtype, count, root)


if __name__ == "__main__":
    main()
