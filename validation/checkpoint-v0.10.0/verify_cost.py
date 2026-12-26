"""macOS CPU diagnostic for the full single-worker verification path.

Run on the same PX01 bytes using both candidate binaries. No file publication
inside the timer. This is not a substitute for full restore benchmarks.
"""
import hashlib
import json
from pathlib import Path
import random
from statistics import median, quantiles
import subprocess
import tempfile

src = Path("target/phi-bf16-README.md")
raw = (src / "raw").read_bytes()
assert hashlib.sha256(raw).hexdigest() == "e1aae0a68c67358ca3b7a3f5522dc07ef898b17d428251a13ef1b59db96dfdf9"
stride = len(raw) // 64
old, new = "target/prev", "target/release/qatq"
rng = random.Random(1011)
with tempfile.TemporaryDirectory(dir="target") as tmp:
    folder = Path(tmp)
    px = folder / "data"
    with (folder / "raw").open("xb") as f:
        for i in range(64):
            block = raw[i * stride:(i + 1) * stride]
            for _ in range(24):
                f.write(block)
    receipt = json.loads(subprocess.check_output(
        [old, "paged", "pack", folder / "raw", px, src / "geometry", "8", "1"]))
    for exe in (old, new):
        subprocess.run([exe, "paged", "restore", px, receipt["pin"], folder / "copy", "1"],
                       stdout=subprocess.DEVNULL, check=True)
        subprocess.run(["cmp", folder / "raw", folder / "copy"], check=True)
        (folder / "copy").unlink()
    print(json.dumps(receipt))
    samples = []
    for trial in range(13):
        row = {}
        for exe in rng.sample([old, new], 2):
            proc = subprocess.run(["/usr/bin/time", "-l", exe, "paged", "verify", px,
                                   receipt["pin"], "1"], capture_output=True, text=True, check=True)
            assert json.loads(proc.stdout)["verified"]
            t = proc.stderr.splitlines()[0].split()
            assert t[1::2] == ["real", "user", "sys"]
            row[exe] = [float(t[0]), float(t[2]) + float(t[4])]
        if trial:
            samples.append(row)
            print(json.dumps(row), flush=True)
    for i, label in enumerate(["wall seconds", "CPU seconds"]):
        savings = [100 * (1 - r[new][i] / r[old][i]) for r in samples]
        print(label, "prior", median(r[old][i] for r in samples),
              "current", median(r[new][i] for r in samples),
              "paired % saved Q1/median/Q3", quantiles(savings, n=4, method="inclusive"))
