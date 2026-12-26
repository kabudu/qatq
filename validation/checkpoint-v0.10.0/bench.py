"""Interleaved warm reads, checks outside each timer. See README for setup."""
from pathlib import Path
import sys, tempfile, hashlib, subprocess, json, statistics, random, time

prior = "--prior" in sys.argv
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
    variants=["lp","px","plain","px4"]
    if prior:
        variants.extend(["prior","prior4"])
        out=d/"prior"
        pack["prior"],body=timed("target/prev","paged","pack",src/"raw",out,src/"geometry","8","1")
        files["prior"]=(out,json.loads(body)["pin"])
        # Both generations must be able to read each other's files.
        for exe,fmt in [(new,"prior"),("target/prev","px")]:
            file,pin=files[fmt]
            timed(exe,"paged","restore",file,pin,d/"cross","2")
            assert (d/"cross").read_bytes()==raw
            (d/"cross").unlink()
    sizes={k:p.stat().st_size for k,(p,_) in files.items()}
    rows=[]
    for i in range(21):
        row={}
        for name in rng.sample(variants,len(variants)):
            path,pin=files[name.removesuffix("4")]
            exe="target/prevmeasure" if name.startswith("prior") else "target/measure"
            lines=timed(exe,path,pin,src/"raw",name.replace("prior","px"))[1].splitlines()
            assert len(lines)==4
            row[name]=[statistics.median(x) for x in zip(*(map(int,s.split()) for s in lines[1:]))]
        if i:
            rows.append(row)
    result=dict(name=c["capture"],sha=c["sha256"],raw=len(raw),sizes=sizes,lp_budget=plan["budget_bytes"],lp_layout=plan["selected_layout"],save_ns=initial[0],planning_ns=planning,pack_ns=pack,trials=rows)
    print(json.dumps(result),flush=True)

for line in captures.read_text().splitlines():
    with tempfile.TemporaryDirectory(dir="target") as td:
        measure(json.loads(line),Path(td))
