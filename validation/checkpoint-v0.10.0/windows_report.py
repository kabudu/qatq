from statistics import median
from pathlib import Path
import sys, json
data = list(map(json.loads, Path(sys.argv[1]).read_text().splitlines()))
assert len({r["name"] for r in data})==8
print("Positive % = median paired time saved. Full | prefix 8 | offset 37 length 13 | tails 4 / 8 / 16 / 32.")
for r in data:
    print(r["name"], r["layout"], "LP01/prior/new", *r["sizes"], "budget headroom", r["budget"]-r["sizes"][2])
    for baseline, name in enumerate(["LP01", "prior grid"]):
        print(name, *(f"{median(100*(1-t[2][i]/t[baseline][i]) for t in r['trials']):+.1f}%" for i in range(7)))
    if len(r["trials"][0][2])==8:
        print("Full 4 vs LP01 1", f"{median(100*(1-t[2][7]/t[0][0]) for t in r['trials']):+.1f}%")
