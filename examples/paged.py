"""Run with python3 examples/paged.py /path/to/qatq. No model or network required."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

def demo(d, binary):
    def run(*args):
        return json.loads(subprocess.check_output([binary, "paged", *args], cwd=d))

    # One layer, two streams, four 16-bit words per token. Demo identity only.
    shape = dict(identity="0"*64, layers=[0], heads=[0], width=4, dtype="F16")
    (d / "geometry").write_text(json.dumps(shape))
    raw = bytes(range(256)) * 4096
    (d / "kv").write_bytes(raw)
    base = run("pack", "kv", "base", "geometry", "8", "2")
    pin = base["pin"]
    run("verify", "base", pin, "2")
    run("gather", "base", pin, "keys", "0:0:8")
    assert (d / "keys").read_bytes() == raw[:64]
    run("restore", "base", pin, "copy", "2")
    assert (d / "copy").read_bytes() == raw
    # Change only the first K token. A real donor must be runtime-compatible.
    (d / "update").write_bytes(bytes([255])*8 + raw[8:])
    donor = run("pack", "update", "other", "geometry", "0", "1")
    changed = run("patch", "base", pin, "patched", "0", "1", "other", donor["pin"],
                  "--reuse-verified")
    diff = run("diff", "base", pin, "patched", changed["pin"])
    assert diff["changed_tiles"] == 1
    run("restore", "patched", changed["pin"], "new", "2")
    assert (d / "new").read_bytes() == (d / "update").read_bytes()
    print("Verified 64 prefix bytes and two exact restores. One changed tile.")
    print("Raw bytes", len(raw), "stored bytes", base["file_bytes"],
          "copied without decoding", changed["copied_without_decode"])

if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as root:
        demo(Path(root), Path(shutil.which(sys.argv[1]) or sys.argv[1]).resolve() if len(sys.argv)>1 else shutil.which("qatq") or "qatq")
