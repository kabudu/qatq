"""Paired warm full-restore speed and verification-time comparisons."""
import json
from pathlib import Path
from statistics import median, quantiles
import sys


def saved(a, b):
    return 100 * (1 - a / b)


rows = list(map(json.loads, Path(sys.argv[1]).read_text().splitlines()))
assert len({r["name"] for r in rows}) == len(rows) == 8
print("Median ms LP01 / prior / current. Paired time saved vs LP01 [Q1,Q3], prior, verify vs prior.")
columns = []
for r in rows:
    trials = r["trials"]
    assert len(trials) == 36 and all(len(t) == 3 for t in trials)
    times = [median(t[i][0] for t in trials) / 1e6 for i in range(3)]
    lo, mid, hi = quantiles([saved(t[2][0], t[0][0]) for t in trials], n=4, method="inclusive")
    prior, verify = [median(saved(t[2][i], t[1][i]) for t in trials) for i in range(2)]
    columns.append((mid, prior, verify))
    print(r["name"], r["layout"], *(f"{v:.2f}" for v in times),
          f"{mid:+.1f}% [{lo:+.1f},{hi:+.1f}] {prior:+.1f}% {verify:+.1f}%")
print("Capture medians", *(f"{median(c):+.1f}%" for c in zip(*columns)))
