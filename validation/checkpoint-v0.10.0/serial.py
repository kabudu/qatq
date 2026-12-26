"""Balanced standalone restores. Reproduce the original matched PX01 pin."""
from contextlib import ExitStack
from itertools import permutations
import json
from pathlib import Path
import subprocess
import tempfile


def cli(*args):
    return json.loads(subprocess.check_output(args))


def measure(ref, d):
    src = Path("target") / ref["name"]
    profile = d / "profile"
    profile.write_text(json.dumps(ref["workload"]))
    base = cli("target/base", "save", src/"raw", d/"base", "--geometry", src/"geometry",
               "--optimize", "restore", "--max-size-overhead", "0%")
    lp = cli("target/base", "optimize", d/"base", d/"lp", "--pin", base["pin"],
             "--workload", profile, "--max-size-overhead", "2%")
    assert lp["budget_bytes"] == ref["budget"]
    plan = cli("target/release/qatq", "paged", "plan", src/"raw", d/"px", src/"geometry",
               profile, "8", "1", str(ref["budget"]))
    assert plan == ref["plan"] and (d/"px").stat().st_size == ref["sizes"][2]
    trials = []
    with ExitStack() as stack:
        procs = []
        for name in ["092", "prev", "candidate"]:
            path, pin = (d/"lp", lp["pin"]) if name == "092" else (d/"px", plan["pin"])
            procs.append(stack.enter_context(subprocess.Popen(
                ["target/serial-"+name, src/"raw", path, pin],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)))
        for order in [(0, 1, 2)] + list(permutations(range(3))) * 6:
            row = [None] * 3
            for i in order:
                p = procs[i]
                p.stdin.write("\n")
                p.stdin.flush()
                row[i] = json.loads(p.stdout.readline())
                assert row[i][0] > 0 and (i == 0 or row[i][1] > 0)
            trials.append(row)
        for p in procs:
            p.stdin.close()
            assert p.wait() == 0
    print(json.dumps(dict(name=src.name, lp=lp["pin"], layout=lp["selected_layout"],
                          px=plan["pin"], trials=trials[1:])), flush=True)


refs = list(map(json.loads, Path(__file__).with_name("planner.jsonl").read_text().splitlines()))
assert len({r["name"] for r in refs}) == len(refs) == 8
for ref in refs:
    with tempfile.TemporaryDirectory(dir="target") as tmp:
        measure(ref, Path(tmp))
