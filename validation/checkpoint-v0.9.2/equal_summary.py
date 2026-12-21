"""Summarize interleaved warm trials. Positive percentages mean faster."""
import json
from pathlib import Path
from statistics import median, quantiles
import sys

here = Path(__file__).parent
rows = [json.loads(line) for line in Path(sys.argv[1] if len(sys.argv)>1 else here/"equal.jsonl").read_text().splitlines()]
hashes = {r["capture"]: r["sha256"] for r in map(json.loads, (here/"probe.jsonl").read_text().splitlines())}
if len(sys.argv)==1:
    assert sorted((r["name"],r["percent"],r["seed"]) for r in rows) == sorted(
        (n,p,s) for n in hashes for p in (0,2) for s in (9211,9212))

def change(pairs, metric):
    gains = [100*(1-metric(pair["new"])/metric(pair["old"])) for pair in pairs]
    q1,mid,q3 = quantiles(gains, n=4, method="inclusive")
    return f"{mid:+.2f}[{q1:+.2f},{q3:+.2f}]"

print("capture cap% seed budget old_B new_B layout decision amplification plan_ms(old/new)")
for r in rows:
    a,b = (r["plans"][k] for k in ("old","new"))
    assert r["sha256"]==hashes[r["name"]]
    assert all(a[k]==b[k] for k in ("budget_bytes","smallest_tested_bytes","content_id"))
    assert all(p["selected_bytes"]<=p["budget_bytes"] for p in (a,b))
    assert len(r["full"])==len(r["windows"])==20
    assert len(r["tail"])==(120 if r["name"].startswith("qwen-bf16") else 0)
    print(r["name"],r["percent"],r["seed"],a["budget_bytes"],a["selected_bytes"],b["selected_bytes"],
          b["selected_layout"],b["layout_decision"],b["efficiency"]["selected"]["window_decode_amplification"],
          "/".join(f"{p['wall_ns']/1e6:.2f}" for p in (a,b)))

print("capture cap% pairs full_ms(old/new) paired savings % median[Q1,Q3] for full, profile, shifted profile, prefix")
for name,pct in sorted({(r["name"],r["percent"]) for r in rows}):
    full,windows,tail = ([x for r in rows if (r["name"],r["percent"])==(name,pct) for x in r[k]]
                         for k in ("full","windows","tail"))
    print(name,pct,len(full),"/".join(f"{median(x[k][0] for x in full)/1e6:.3f}" for k in ("old","new")),
          change(full,lambda t:t[0]),change(windows,lambda t:9*t[1]+t[3]),
          change(windows,lambda t:9*t[2]+t[3]),change(windows,lambda t:t[1]))
    if tail:
        a,b = (quantiles([x[k] for x in tail],n=100,method="inclusive")[94] for k in ("old","new"))
        print("  full tail pairs",len(tail),"p95 ms old/new",f"{a/1e6:.3f}/{b/1e6:.3f}",
              "p95 savings %",f"{100*(1-b/a):+.2f}","paired median and IQR",change(tail,lambda t:t))
