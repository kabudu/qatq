"""Balanced standalone restores. Reproduce the original matched PX01 pin."""
from contextlib import ExitStack
from itertools import permutations
import json
from pathlib import Path
import shutil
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
    pack = cli("target/release/qatq", "paged", "pack", src/"raw", d/"pack",
               src/"geometry", "8", "1")
    assert pack["pin"] == ref["pins"][1]
    shutil.copyfile(d/"px", d/"reference")
    trials = []
    with ExitStack() as stack:
        procs = []
        for name, path, pin in [("092", "lp", lp["pin"]), ("prev", "reference", plan["pin"]),
                                ("candidate", "px", plan["pin"]), ("candidate", "pack", pack["pin"])]:
            procs.append(stack.enter_context(subprocess.Popen(
                ["target/serial-"+name, src/"raw", d/path, pin],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)))

        def run(i, op):
            p = procs[i]
            p.stdin.write(op+"\n")
            p.stdin.flush()
            ns = int(p.stdout.readline())
            assert ns > 0
            return ns

        for order in [(0, 1, 2, 3)] + list(permutations(range(4))) * 2:
            row = [[None, 0] for _ in range(4)]
            for i in order:
                row[i][0] = run(i, "restore")
            trials.append(row)
        for t, row in enumerate(trials):
            for i in ((1, 2) if t % 2 else (2, 1)):
                row[i][1] = run(i, "verify")
        for p in procs:
            p.stdin.close()
            assert p.wait() == 0
    print(json.dumps(dict(name=src.name, lp=lp["pin"], layout=lp["selected_layout"],
                          px=plan["pin"], pack=pack["pin"], trials=trials[1:])), flush=True)


refs = list(map(json.loads, Path(__file__).with_name("planner.jsonl").read_text().splitlines()))
assert len({r["name"] for r in refs}) == len(refs) == 8
for ref in refs:
    with tempfile.TemporaryDirectory(dir="target") as tmp:
        measure(ref, Path(tmp))
