"""Summarise time saved relative to the earlier PX01 build in --prior trials."""
import json
from pathlib import Path
from statistics import quantiles
import sys

expected = {
    c["capture"]: c["sha256"]
    for c in map(json.loads, Path("validation/checkpoint-v0.9.2/probe.jsonl").read_text().splitlines())
}
assert len(expected) == 4
print("Positive % = median paired time saved vs prior PX01 [Q1,Q3].")
print("Full 1 | Full 4 | prefix | shifted | tail | fresh prefix | full via windows")
for line in Path(sys.argv[1]).read_text().splitlines():
    r = json.loads(line)
    assert expected.pop(r["name"]) == r["sha"]
    trials = r["trials"]
    assert len(trials) == 20
    print(r["name"], "prior", r["sizes"]["prior"], "new", r["sizes"]["px"],
          "budget headroom", r["lp_budget"] - r["sizes"]["px"])
    metrics = []
    for suffix, i in [("", 0), ("4", 0), *(("", n) for n in range(1, 6))]:
        pairs = [(t["px" + suffix][i], t["prior" + suffix][i]) for t in trials]
        assert all(min(p) > 0 for p in pairs)
        q1, mid, q3 = quantiles([100 * (1 - new / old) for new, old in pairs],
                                n=4, method="inclusive")
        metrics.append(f"{mid:+.1f}% [{q1:+.1f},{q3:+.1f}]")
    print(" | ".join(metrics))
assert not expected
