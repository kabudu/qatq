"""Interleaved warm reads, checks outside each timer. See README for setup."""
from pathlib import Path
import tempfile, hashlib, subprocess, json, statistics, random, time

old = "target/base"
new = "target/release/qatq"
rng = random.Random(1010)
captures = Path("validation/checkpoint-v0.9.2/probe.jsonl")
def timed(*args):
    start = time.perf_counter_ns()
    body = subprocess.check_output(args)
    return time.perf_counter_ns()-start,body

def measure(c,d):
    src = Path("target")/c["capture"]
    raw = (src/"raw").read_bytes()
    assert hashlib.sha256(raw).hexdigest()==c["sha256"]
    profile=d/"profile"
    profile.write_text('{"full_weight":1,"requests":[{"start":0,"end":8,"weight":9}]}')
    base=d/"base"
    initial=timed(old,"save",src/"raw",base,"--geometry",src/"geometry","--optimize","restore","--max-size-overhead","0%")
    base_pin=json.loads(initial[1])["pin"]
    lp=d/"lp"
    planning,body=timed(old,"optimize",base,lp,"--pin",base_pin,"--workload",profile,"--max-size-overhead","2%")
    plan=json.loads(body)
    files={"lp":(lp,plan["pin"])}
    pack={}
    for name,prefix in [("px","8"),("plain","0")]:
        out=d/name
        pack[name],body=timed(new,"paged","pack",src/"raw",out,src/"geometry",prefix,"1")
        files[name]=(out,json.loads(body)["pin"])
    sizes={k:p.stat().st_size for k,(p,_) in files.items()}
    rows=[]
    for i in range(13):
        row={}
        for name in rng.sample(["lp","px","plain","px4"],4):
            path,pin=files["px" if name=="px4" else name]
            lines=timed("target/measure",path,pin,src/"raw",name)[1].splitlines()
            assert len(lines)==4
            row[name]=[statistics.median(x) for x in zip(*(map(int,s.split()) for s in lines[1:]))]
        if i:
            rows.append(row)
    result=dict(name=c["capture"],sha=c["sha256"],raw=len(raw),sizes=sizes,lp_budget=plan["budget_bytes"],lp_layout=plan["selected_layout"],save_ns=initial[0],planning_ns=planning,pack_ns=pack,trials=rows)
    print(json.dumps(result),flush=True)

for line in captures.read_text().splitlines():
    with tempfile.TemporaryDirectory(dir="target") as td:
        measure(json.loads(line),Path(td))
