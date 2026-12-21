"""Separate Qwen BF16 file effects from reader effects under matched ceilings."""
from pathlib import Path
import json
from itertools import permutations
import random
import tempfile
from equal import execute, timing

d = Path("target/qwen-bf16-README.md")
raw = d / "raw"
pin = (d / "base.pin").read_text()
rng = random.Random(9213)
for pct in (0,2):
    with tempfile.TemporaryDirectory(dir="target") as folder:
        temp = Path(folder)
        profile = temp/"profile"
        profile.write_text('{"full_weight":1,"requests":[{"start":0,"end":8,"weight":9}]}')
        cmds, plans = {}, {}
        for label,exe,args in (("old","target/base",[]),("new","target/release/qatq",["--workload",profile])):
            out = temp/label
            plan = json.loads(execute(exe,"optimize",d/"base",out,"--pin",pin,"--max-size-overhead",f"{pct}%",*args))
            plans[label] = plan
            for reader,binary in (("old","target/old"),("new","target/full")):
                cmds[reader+"_"+label] = [binary,out,plan["pin"],raw]
        for key in ("budget_bytes","content_id","smallest_tested_bytes"):
            assert plans["old"][key] == plans["new"][key]
        orders = list(permutations(cmds))*20
        rng.shuffle(orders)
        trials = [{key:timing(cmds[key],True) for key in order} for order in orders]
        print(json.dumps(dict(percent=pct,plans=plans,trials=trials)),flush=True)
