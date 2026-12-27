"""One private set of files per capture, retained across both phases and builds."""
from contextlib import ExitStack
from itertools import permutations
import hashlib
import json
from pathlib import Path
import subprocess
import sys

root = Path("target/frozen")
refs = list(map(json.loads, Path(__file__).with_name("planner.jsonl").read_text().splitlines()))
assert len({r["name"] for r in refs}) == len(refs) == 8


def cli(*args):
    return json.loads(subprocess.check_output(args))


def fingerprint(d, name):
    return hashlib.sha256((d/name).read_bytes()).hexdigest()


def prepare(ref, src, d):
    d.mkdir(mode=0o700)
    profile = d/"profile"
    profile.write_text(json.dumps(ref["workload"]))
    base = cli("target/base", "save", src/"raw", d/"base", "--geometry", src/"geometry",
               "--optimize", "restore", "--max-size-overhead", "0%")
    lp = cli("target/base", "optimize", d/"base", d/"lp", "--pin", base["pin"],
             "--workload", profile, "--max-size-overhead", "2%")
    assert lp["budget_bytes"] == ref["budget"]
    files = {"lp": lp["pin"]}
    for name in ["plan", "strict"]:
        limit = [str(ref["budget"])] if name == "plan" else []
        plan = cli("target/prev", "paged", "plan", src/"raw", d/name, src/"geometry",
                   profile, "8", "1", *limit)
        assert plan == ref[name] and (d/name).stat().st_size == plan["file_bytes"]
        files[name] = plan["pin"]
    (d/"base").unlink()
    manifest = dict(name=ref["name"], layout=lp["selected_layout"], pins=files,
                    size={k: (d/k).stat().st_size for k in files},
                    sha={k: fingerprint(d, k) for k in files})
    (d/"manifest").write_text(json.dumps(manifest))


def measure(ref, src, d, repeats):
    meta = json.loads((d/"manifest").read_text())
    assert meta["name"] == ref["name"]
    assert meta["pins"]["plan"] == ref["plan"]["pin"]
    assert meta["pins"]["strict"] == ref["strict"]["pin"]
    assert meta["size"]["plan"] <= ref["budget"]
    # Independent files for every process, even for identical planned bytes.
    for name in ("plan", "strict"):
        dest = d/("candidate-"+name)
        limit = [str(ref["budget"])] if name == "plan" else []
        check = d/"replay"
        receipt = cli("target/release/qatq", "paged", "plan", src/"raw", check,
                      src/"geometry", d/"profile", "8", "4", *limit)
        assert receipt == ref[name] and fingerprint(d, "replay") == meta["sha"][name]
        if dest.exists():
            check.unlink()
        else:
            check.rename(dest)
        assert fingerprint(d, dest.name) == meta["sha"][name]
        cli("target/release/qatq", "paged", "verify", dest, meta["pins"][name], "1")
        cli("target/release/qatq", "paged", "restore", dest, meta["pins"][name], d/"out", "4")
        assert fingerprint(d, "out") == ref["sha"]
        (d/"out").unlink()
    trials = {"full": [], "mixed": [], "fresh": []}
    with ExitStack() as stack:
        procs = []
        for exe, k in [("092","lp"), ("prev","plan"), ("new","plan"), ("new","strict")]:
            assert fingerprint(d, k) == meta["sha"][k]
            procs.append(stack.enter_context(subprocess.Popen(
                ["target/frozen-"+exe, src/"raw", d/("candidate-"+k if exe == "new" else k), meta["pins"][k]],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)))
        orders = list(permutations(range(4))) * repeats
        for index, order in enumerate([(0,1,2,3), (3,2,1,0)] + orders):
            for op in (("mixed", "full") if index % 2 else ("full", "mixed")):
                row = [None] * 4
                for i in (order if op == "full" else reversed(order)):
                    p = procs[i]
                    p.stdin.write(op+"\n")
                    p.stdin.flush()
                    row[i] = json.loads(p.stdout.readline())
                    assert len(row[i]) == (6 if op == "mixed" else 1) and min(row[i]) > 0
                if index >= 2:
                    trials[op].append(row)
        for index, order in enumerate([(0,1,2,3)] + orders):
            row = [None] * 4
            for i in order:
                p = procs[i]
                p.stdin.write("fresh\n")
                p.stdin.flush()
                row[i] = json.loads(p.stdout.readline())
                assert len(row[i]) == 9 and min(row[i]) > 0
            if index:
                trials["fresh"].append(row)
        for p in procs:
            p.stdin.close()
            assert p.wait() == 0
    assert all(fingerprint(d, k) == v for k, v in meta["sha"].items())
    assert all(fingerprint(d, "candidate-"+k) == meta["sha"][k] for k in ("plan","strict"))
    print(json.dumps(dict(**meta, **trials)), flush=True)


if not __debug__:
    raise RuntimeError("Enable Python assertions")
mode = sys.argv[1]
if mode == "measure":
    assert 1 <= int(sys.argv[2]) <= 20
assert mode in ("prepare", "measure")
if mode == "prepare":
    root.mkdir(mode=0o700)
for ref in refs:
    src = Path("target") / ref["name"]
    assert fingerprint(src, "raw") == ref["sha"]
    d = root / ref["name"]
    if mode == "prepare":
        prepare(ref, src, d)
    else:
        measure(ref, src, d, int(sys.argv[2]))
