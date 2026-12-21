"""Assess repeatability on a near-guard capture, including fallbacks."""
import tempfile,subprocess,json
from pathlib import Path
d=Path("target/qwen-bf16-README.md")
with tempfile.TemporaryDirectory() as temp:
    w=Path(temp)/"profile"
    w.write_text('{"full_weight":1,"requests":[{"start":0,"end":8,"weight":9}]}')
    for i in range(30):
        r=json.loads(subprocess.check_output(["target/release/qatq","analyze",d/"base","--pin",(d/"base.pin").read_text(),"--workload",w]))
        e=r["efficiency"]
        print(i,r["adaptive"],e["input"]["estimated_full_ns"],e["selected"]["estimated_full_ns"],r["selected_bytes"],r.get("adaptive_full_replay_ratio"))
