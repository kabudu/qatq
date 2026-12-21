"""Qwen BF16 full-only comparison, same harness built against each version."""
from pathlib import Path
import json,subprocess,tempfile,random,statistics
d=Path("target/qwen-bf16-README.md")
pin=(d/"base.pin").read_text()
with tempfile.TemporaryDirectory() as tmp:
    w=Path(tmp)/"w"
    out=Path(tmp)/"out"
    w.write_text('{"full_weight":1,"requests":[{"start":0,"end":8,"weight":9}]}')
    plan=json.loads(subprocess.check_output(["target/release/qatq","optimize",d/"base",out,"--pin",pin,"--workload",w]))
    print(json.dumps(plan),flush=True)
    cmds={"old":["target/old",d/"base",pin,d/"raw"],"control":["target/full",d/"base",pin,d/"raw"],"next":["target/full",out,plan["pin"],d/"raw"]}
    rng=random.Random(9204)
    for _ in range(240):
        keys=list(cmds)
        rng.shuffle(keys)
        row={}
        for k in keys:
            t=list(map(int,subprocess.check_output(cmds[k]).split()))
            assert len(t)==4
            row[k]=t[-1]
        print(json.dumps(row))
