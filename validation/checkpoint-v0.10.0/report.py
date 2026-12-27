from statistics import median,quantiles
import json,sys
from pathlib import Path
lines=Path(sys.argv[1]).read_text().splitlines()
assert len(lines)==4
print("Full restore | warm prefix | shifted | tail | fresh handle prefix | full via windows. Positive % = time saved vs LP01, [Q1,Q3].")
for line in lines:
    r=json.loads(line)
    print(r["name"],r["lp_layout"],"budget",r["lp_budget"],"raw",r["raw"],r["sizes"])
    assert len(r["trials"])==20 and all(len(t["px"])==len(t["lp"])==6 and len(t["plain"])==6 and len(t["px4"])==1 for t in r["trials"])
    print("one-time pack ms, LP save+plan / PX",round((r["save_ns"]+r["planning_ns"])/1e6,1),round(r["pack_ns"]["px"]/1e6,1))
    variants=["lp","px","plain","px4"]
    if "prior" in r["sizes"]:
        assert all(len(t["prior"])==6 and len(t["prior4"])==1 for t in r["trials"])
        variants.extend(["prior","prior4"])
    for k in variants:
        def stats(i):
            ns=[t[k][i] for t in r["trials"]]
            pct=[100*(1-t[k][i]/t["lp"][i]) for t in r["trials"]]
            q=quantiles(pct,n=4,method="inclusive")
            return f"{median(ns)/1e6:.3f}ms {q[1]:+.1f}% [{q[0]:+.1f},{q[2]:+.1f}]"
        print(k,*(stats(i) for i in range(len(r["trials"][0][k]))))
