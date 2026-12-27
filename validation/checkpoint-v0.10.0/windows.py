"""Broader layout check. Run verify_inputs.py first."""
import json
from pathlib import Path
import subprocess
import tempfile

def run(*args):
    return json.loads(subprocess.check_output(args))

def compare(src, d):
    profile = d / "profile"
    profile.write_text('{"full_weight":1,"requests":[{"start":0,"end":8,"weight":9}]}')
    base = run("target/base", "save", src/"raw", d/"base", "--geometry", src/"geometry",
               "--optimize", "restore", "--max-size-overhead", "0%")
    lp = run("target/base", "optimize", d/"base", d/"lp", "--pin", base["pin"],
             "--workload", profile, "--max-size-overhead", "2%")
    pins = [lp["pin"]]
    for name, exe in [("prior","target/prev"),("current","target/release/qatq")]:
        result = run(exe, "paged", "pack", src/"raw", d/name, src/"geometry", "8", "1")
        pins.append(result["pin"])
    sizes = [(d/name).stat().st_size for name in ("lp","prior","current")]
    timings = subprocess.check_output(["target/windows", src/"raw", d, *pins])
    trials = [[None]*3 for _ in range(12)]
    for line in timings.splitlines():
        trial, variant, times = json.loads(line)
        assert len(times)==7+int(variant>0) and min(times)>0 and trials[trial-1][variant] is None
        trials[trial-1][variant] = times
    assert all(all(row) for row in trials)
    print(json.dumps(dict(name=src.name, layout=lp["selected_layout"], budget=lp["budget_bytes"],
                          sizes=sizes, pins=pins, trials=trials)), flush=True)

for src in sorted(Path("target").glob("*-*.md")):
    with tempfile.TemporaryDirectory(dir="target") as tmp:
        compare(src, Path(tmp))
