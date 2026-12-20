"""Summarise minimum-size LP01 vs v0.9.0 on paired observations."""
import json
import statistics
import sys

for path in sys.argv[1:]:
    for line in open(path):
        r=json.loads(line)
        f=r["stats"]["small"]
        size=100*(1-f["selected_bytes"]/f["input_bytes"])
        vals=[]
        for i in (0,1):
            med=statistics.median
            times=lambda group: med(x[i] for x in group[1:])
            diffs=[100*(1-times(a)/times(b)) for a,b in zip(r["samples"]["small"],r["samples"]["base"])]
            vals.append(med(diffs))
        print(f"| {r['case'].split('-README')[0]} | {r['elapsed']['base']:.2f} | {r['elapsed']['small']:.2f} | {vals[0]:.1f}% | {vals[1]:.1f}% | {size:.2f}% |")
