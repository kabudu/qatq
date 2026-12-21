import json
from pathlib import Path
from statistics import median,quantiles

for line in Path(__file__).with_name("cross.jsonl").read_text().splitlines():
    r = json.loads(line)
    plans = r["plans"]
    print(r["percent"],plans["new"]["selected_layout"],"same pin",plans["new"]["pin"]==plans["old"]["pin"])
    assert len(r["trials"]) == 480
    for key in sorted(r["trials"][0]):
        times = [t[key]/1e6 for t in r["trials"]]
        print("reader_file",key,"median/p95 ms",round(median(times),3),round(quantiles(times,n=100,method="inclusive")[94],3))
