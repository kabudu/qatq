"""macOS per-process peak RSS in bytes, outside the timing trials."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

def run(*args):
    proc = subprocess.run(["/usr/bin/time", "-l", binary, "paged", *args],
                          check=True, capture_output=True, text=True)
    rss = next(int(line.split()[0]) for line in proc.stderr.splitlines()
               if "maximum resident set size" in line)
    assert 0 < rss < 256 * 1024**2
    return json.loads(proc.stdout), rss

with tempfile.TemporaryDirectory(dir="target") as tmp:
    root = Path(tmp)
    binary = root / "qatq"
    shutil.copy2("target/release/qatq", binary)
    print("Capture | pack 1 | restore 1 | restore 4 | peak RSS bytes")
    for line in Path("validation/checkpoint-v0.9.2/probe.jsonl").read_text().splitlines():
        c = json.loads(line)
        d = Path("target") / c["capture"]
        raw = (d / "raw").read_bytes()
        assert hashlib.sha256(raw).hexdigest() == c["sha256"]
        px = root / "px"
        out = root / "raw"
        result, pack = run("pack", d / "raw", px, d / "geometry", "8", "1")
        peaks = []
        for workers in ("1", "4"):
            _, rss = run("restore", px, result["pin"], out, workers)
            assert out.read_bytes() == raw
            peaks.append(rss)
            out.unlink()
        print(d.name, pack, *peaks)
        px.unlink()
