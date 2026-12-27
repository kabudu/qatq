"""Paired warm results, positive means less time. Summarize captures separately before taking medians."""
import json
from pathlib import Path
from statistics import median, quantiles
import sys


def mix(t):
    return t[0] + 4*t[1] + 2*t[2] + 3*t[3]


def saved(rows, a, b, metric):
    return [100*(1-metric(t[a])/metric(t[b])) for t in rows]


def metrics(r):
    full, mixed = r["full"], r["mixed"]
    assert len(full) == len(mixed) > 0 and len(full) % 24 == 0
    for phase, n in [(full, 1), (mixed, 6)]:
        assert all(len(t) == 4 and all(len(v) == n and min(v) > 0 for v in t) for t in phase)
    for name, a, b in [("plan/092",2,0), ("plan/prev",2,1), ("strict/092",3,0)]:
        cols = [saved(full,a,b,lambda t:t[0]), saved(mixed,a,b,mix)]
        cols.extend(saved(mixed,a,b,lambda t:t[i]) for i in range(6))
        assert len(r["fresh"]) == len(full)
        assert all(len(t) == 4 and all(len(v) == 9 and min(v) > 0 for v in t) for t in r["fresh"])
        cols.extend(saved(r["fresh"],a,b,lambda t:t[i]) for i in range(9))
        # Synthetic cost for a caller opening a new handle for every request.
        # Pair the same permutation index across phases. This is not a trace.
        def cold_handle(i, j):
            v = r["fresh"][i][j]
            return full[i][j][0] + 4*v[0] + 2*v[3] + 3*v[6]
        cols.append([100*(1-cold_handle(i,a)/cold_handle(i,b)) for i in range(len(full))])
        yield name, cols


def main():
    if not __debug__:
        raise RuntimeError("Enable assertions")
    rows = list(map(json.loads, Path(sys.argv[1]).read_text().splitlines()))
    refs = {r["name"]:r for r in map(json.loads,Path(__file__).with_name("planner.jsonl").read_text().splitlines())}
    assert len(rows) == 8 and {r["name"] for r in rows} == set(refs)
    print("Paired time saved %, dedicated full | mix | mixed full | prefix | shifted | tail | unseen 17 | unseen 53 | 1st/2nd/3rd prefix, shifted, tail | estimated new-handle mix")
    totals = {}
    for r in rows:
        ref = refs[r["name"]]
        for k in ("plan", "strict"):
            assert r["pins"][k] == ref[k]["pin"] and r["size"][k] == ref[k]["file_bytes"]
        print(r["name"], r["layout"], len(r["mixed"]))
        for name, cols in metrics(r):
            totals.setdefault(name, []).append(list(map(median, cols)))
            print(name, *["%+.1f [%+.1f,%+.1f]" % (m,lo,hi)
                  for lo,m,hi in (quantiles(col,n=4,method="inclusive") for col in cols)])
    for name, data in totals.items():
        print(name, "capture medians", *[round(median(c),1) for c in zip(*data)])


if __name__ == "__main__":
    main()
