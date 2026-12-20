"""Interleave whole-file restore drivers using verified local captures only."""
import hashlib
import json
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path

root = Path(__file__).resolve().parent.parent
if len(sys.argv)!=2 or not sys.argv[1].isalnum():
    sys.exit("Pass a new alphanumeric run name, e.g. bench.py trial2")
rng = random.Random(92 if sys.argv[1]=="repeat" else 91)
median = statistics.median
for line in (root / "captures.txt").read_text().splitlines():
    name, size, digest, pin = line.split()
    p = Path(name)
    assert hashlib.sha256((p / "raw").read_bytes()).hexdigest() == digest
    assert (p / "pin").read_text() == pin
    if "README" not in name:
        continue
    out = p / sys.argv[1]
    if out.exists():
        sys.exit(f"Use a new run name. {out} already exists")
    out.mkdir()
    stats = {}
    readers = {"base": ["target/old", p/"base", pin, p/"raw"],
               "control": ["target/new", p/"base", pin, p/"raw"]}
    old = json.loads(next(l for l in (root/"samples.jsonl").read_text().splitlines()
                          if json.loads(l)["case"] == p.name))
    # The saved review files have known pins. A fresh replay has to plan
    # again because local measurements affect the chosen representation.
    ref = p / "reviewed"
    if not ref.exists():
        ref = out / "reference"
        ref.mkdir()
        train = p.with_name(p.name.replace("README","CHANGELOG"))
        dictionary = ref / "training.qdict"
        dp = json.loads(subprocess.check_output(["target/prevcli","dictionary","train",
            train/"base", dictionary, "--pin",(train/"pin").read_text()]))["dictionary_pin"]
        for name in ["fast","small","dict"]:
            flags = ["--dictionary",dictionary,"--dictionary-pin",dp] if name=="dict" else []
            old["stats"][name] = json.loads(subprocess.check_output(["target/prevcli","optimize",
                p/"base",ref/name,"--pin",pin,"--max-size-overhead",
                "2%" if name=="fast" else "0%",*flags]))
    for key in ["fast", "small", "dict"]:
        extra = [ref/"training.qdict"] if key == "dict" else []
        args = [ref/key, old["stats"][key]["pin"], p/"raw", *extra]
        readers["prev_"+key] = ["target/prev", *args]
        command = ["target/release/qatq", "optimize", p/"base", out/key,
                   "--pin", pin, "--max-size-overhead", "2%" if key=="fast" else "0%"]
        if extra:
            command.extend(["--dictionary", extra[0], "--dictionary-pin",
                            hashlib.sha256(extra[0].read_bytes()).hexdigest()])
        start = time.monotonic()
        r = json.loads(subprocess.check_output(command))
        r["encode_ms"] = 1000*(time.monotonic()-start)
        assert r["content_id"] == old["stats"][key]["content_id"]
        assert r["selected_bytes"] == (out/key).stat().st_size <= r["budget_bytes"]
        stats[key] = r
        if not extra:
            for cli in ["target/base", "target/prevcli"]:
                subprocess.check_output([cli,"verify",out/key,"--pin",r["pin"]])
        else:
            subprocess.check_output(["target/prevcli","verify",out/key,"--pin",r["pin"],"--dictionary",extra[0]])
        readers[key] = ["target/new", out/key, r["pin"], p/"raw", *extra]
    readers["old_fast"] = ["target/old", *readers["fast"][1:]]
    samples = {k: [] for k in readers}
    for _ in range(15):
        keys = list(readers)
        rng.shuffle(keys)
        for k in keys:
            vals = [list(map(int, x.split())) for x in subprocess.check_output(readers[k],text=True).splitlines()]
            assert len(vals)==4
            samples[k].append(vals)
    result = {}
    for idx, label in enumerate(["elapsed", "cpu"]):
        times = {k:[median(x[idx] for x in group[1:])/1e6 for group in groups]
                 for k,groups in samples.items()}
        result[label] = {k:median(v) for k,v in times.items()}
        for ref in ["base","prev_fast"]:
            diffs = sorted(100*(1-a/b) for a,b in zip(times["fast"],times[ref]))
            result[label+"_"+ref] = [diffs[i] for i in [3,7,11]]
    print(json.dumps(dict(case=p.name,stats=stats,samples=samples,**result)),flush=True)
