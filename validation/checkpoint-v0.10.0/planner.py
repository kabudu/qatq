"""Run verify_inputs.py, then use the planner.rs harness from this directory."""
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import time

old = "target/base"
prior = "target/prev"
new = "target/release/qatq"

def run(*args):
    return json.loads(subprocess.check_output(args))

def compare(src, d):
    raw = (src/"raw").read_bytes()
    geometry = json.loads((src/"geometry").read_text())
    stride = 2 * len(geometry["heads"]) * geometry["width"]
    tokens = len(raw) // (stride * 2 * len(geometry["layers"]))
    profile = d/"profile"
    workload = dict(full_weight=1,requests=[
        dict(start=0,end=8,weight=4),dict(start=37,end=50,weight=2),
        dict(start=tokens-32,end=tokens,weight=3)])
    profile.write_text(json.dumps(workload))
    start = time.perf_counter_ns()
    base = run(old, "save", src/"raw", d/"base", "--geometry", src/"geometry",
               "--optimize", "restore", "--max-size-overhead", "0%")
    lp = run(old, "optimize", d/"base", d/"lp", "--pin", base["pin"],
             "--workload", profile, "--max-size-overhead", "2%")
    lp_ns = time.perf_counter_ns()-start
    start = time.perf_counter_ns()
    previous = run(prior, "paged", "pack", src/"raw", d/"prior", src/"geometry", "8", "1")
    prior_ns = time.perf_counter_ns()-start
    start = time.perf_counter_ns()
    result = run(new,"paged","plan",src/"raw",d/"current",src/"geometry",profile,
                 "8","1",str(lp["budget_bytes"]))
    plan_ns = time.perf_counter_ns()-start
    start=time.perf_counter_ns()
    strict = run(new,"paged","plan",src/"raw",d/"strict",src/"geometry",profile,"8","1")
    strict_ns=time.perf_counter_ns()-start
    pins = [lp["pin"],previous["pin"],result["pin"],strict["pin"]]
    sizes = [(d/name).stat().st_size for name in ("lp","prior","current","strict")]
    assert sizes[1]==result["baseline_bytes"]
    assert sizes[2]==result["file_bytes"]<=lp["budget_bytes"]
    assert sizes[3]==strict["file_bytes"]<=sizes[1]==strict["budget_bytes"]
    assert strict["baseline_bytes"]==sizes[1]
    assert tokens-32>=72
    # Compare one and eight workers with a real capture, including alternate Zstd.
    check = run(new,"paged","plan",src/"raw",d/"parallel",src/"geometry",profile,
                "8","8",str(lp["budget_bytes"]))
    assert check==result and (d/"current").read_bytes()==(d/"parallel").read_bytes()
    run(prior,"paged","restore",d/"current",result["pin"],d/"cross","4")
    assert (d/"cross").read_bytes()==raw
    timings = subprocess.check_output(["target/planner",src/"raw",d,*pins])
    trials = [[None]*4 for _ in range(16)]
    for line in timings.splitlines():
        trial, variant, times = json.loads(line)
        assert len(times)==11+int(variant>0) and min(times)>0 and trials[trial-1][variant] is None
        trials[trial-1][variant] = times
    assert all(all(row) for row in trials)
    print(json.dumps(dict(name=src.name,raw=len(raw),sha=hashlib.sha256(raw).hexdigest(),
                          layout=lp["selected_layout"],budget=lp["budget_bytes"],sizes=sizes,
                          pins=pins,workload=workload,plan=result,strict=strict,
                          pack_ns=[lp_ns,prior_ns,plan_ns,strict_ns],trials=trials)),flush=True)

for src in sorted(Path("target").glob("*-*.md")):
    with tempfile.TemporaryDirectory(dir="target") as tmp:
        compare(src, Path(tmp))
