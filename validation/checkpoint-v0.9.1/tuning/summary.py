"""Audit samples, then display medians of paired reductions for each run."""
from pathlib import Path
from statistics import median
import json
import sys

for path in sys.argv[1:]:
    rows = [json.loads(l) for l in Path(path).read_text().splitlines()]
    assert len({r["case"] for r in rows}) == len(rows) == 4
    for r in rows:
        fast, small, d = (r["stats"][k] for k in ("fast","small","dict"))
        assert d["independent_minimum_bytes"] == small["selected_bytes"]
        assert fast["selected_bytes"] <= small["selected_bytes"] * 102 // 100
        assert fast["content_id"] == small["content_id"] == d["content_id"]
        assert len(r["samples"]) == 9
        for i,label in enumerate(["elapsed","cpu"]):
            times = {k: [median(x[i] for x in group[1:])/1e6 for group in groups]
                     for k, groups in r["samples"].items()}
            assert all(len(v)==15 for v in times.values())
            assert r[label] == {k:median(v) for k,v in times.items()}
            for ref in ["base","prev_fast"]:
                changes = sorted(100*(1-a/b) for a,b in zip(times["fast"],times[ref]))
                assert r[label+"_"+ref] == [changes[j] for j in (3,7,11)]
        ms = r["elapsed"]
        saving = 100*(1-fast["selected_bytes"]/fast["input_bytes"])
        print(f"| {r['case'].split('-README')[0]} | {ms['base']:.2f} | {ms['prev_fast']:.2f} | {ms['fast']:.2f} | {r['elapsed_base'][1]:.1f}% | {r['cpu_base'][1]:.1f}% | {r['elapsed_prev_fast'][1]:.1f}% | {saving:.2f}% | {fast['encode_ms']:.0f} |")
