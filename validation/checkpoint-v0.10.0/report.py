from statistics import median,quantiles
import json,sys
from pathlib import Path
lines=Path(sys.argv[1]).read_text().splitlines()
assert len(lines)==4
for line in lines:
    r=json.loads(line)
    print(r["name"],r["lp_layout"],"budget",r["lp_budget"],"raw",r["raw"],r["sizes"])
    for k in ["lp","px","plain","px4"]:
        def stats(i):
            ns=[t[k][i] for t in r["trials"]]
            pct=[100*(1-t[k][i]/t["lp"][i]) for t in r["trials"]]
            q=quantiles(pct,n=4,method="inclusive")
            return f"{median(ns)/1e6:.3f}ms {q[1]:+.1f}% [{q[0]:+.1f},{q[2]:+.1f}]"
        print(k,*(stats(i) for i in range(len(r["trials"][0][k]))))
