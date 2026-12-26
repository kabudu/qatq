"""Summarise the planner experiment. Positive percentages indicate less time."""
from pathlib import Path
from statistics import median, quantiles
import json
import sys

def summary(pairs):
    values = [100*(1-a/b) for a,b in pairs]
    lo,mid,hi = quantiles(values,n=4,method="inclusive")
    return f"{mid:+.1f}% [{lo:+.1f},{hi:+.1f}]"

rows = list(map(json.loads,Path(sys.argv[1]).read_text().splitlines()))
assert len(rows)==len({r["name"] for r in rows})==8
print("Median paired time saved [Q1,Q3]. Positive means faster.")
print("Mix | full 1 | prefix | shifted | tail 32 | unseen 17:24 | unseen 53:72 | full 4 (vs 1 worker LP01 or 4 prior) | tail 4/8/16 | crossing 5:12 / 45:55")
for r in rows:
    trials=r["trials"]
    assert len(trials)==16 and all([len(v) for v in t]==[11,12,12,12] for t in trials)
    assert r["sizes"][2]<=r["budget"] and r["sizes"][3]<=r["sizes"][1]
    print(r["name"],r["layout"],"raw",r["raw"],"budget",r["budget"],"LP01/prior/matched/strict",r["sizes"])
    print("One-time LP save+plan / prior pack 1w / matched plan 1w / strict plan 1w ms",[round(n/1e6,1) for n in r["pack_ns"]])
    for name,c,b in [("matched vs LP01",2,0),("strict vs prior",3,1),("strict vs LP01",3,0)]:
        def mix(t):
            return t[0]+4*t[1]+2*t[2]+3*t[6]
        def metric(i):
            return summary([(t[c][i],t[b][0 if i==11 and b==0 else i]) for t in trials])
        print(name,summary([(mix(t[c]),mix(t[b])) for t in trials]),
              *(metric(i) for i in [0,1,2,6,7,8,11,3,4,5,9,10]))
