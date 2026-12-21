"""Run with base.sh, probe.py and build.sh outputs."""
import hashlib, json, random, subprocess, tempfile, time
from pathlib import Path
from statistics import median

q="target/release/qatq"
def run(*args):
    return subprocess.check_output(args)
def measure(cmd):
    lines=run(*cmd).decode().splitlines()
    assert len(lines)==4
    return [median(xs) for xs in zip(*(map(int,row.split()) for row in lines[1:]))]

def checked(d,f,p):
    out=f.with_suffix(".restored")
    run("target/base","restore",f,out,"--pin",p)
    assert out.read_bytes()==(d/"raw").read_bytes()
    out.unlink()
    bad=f.with_suffix(".bad")
    data=bytearray(f.read_bytes())
    data[-1]^=1
    bad.write_bytes(data)
    before=set(f.parent.iterdir())
    r=subprocess.run([q,"restore",bad,out,"--pin",p],capture_output=True)
    assert r.returncode>0 and set(f.parent.iterdir())==before
    bad.unlink()

def bench(d,seed,temp):
    p=(d/"base.pin").read_text()
    raw=d/"raw"
    f=temp/"next"
    w=temp/"profile"
    req={"weight":9,"start":0,"end":8}
    def profile(r):
        w.write_text(json.dumps(dict(full_weight=1,requests=[r])))
    profile(req)
    args=["optimize",d/"base",f,"--pin",p]
    plan=json.loads(run(q,*args,"--workload",w))
    assert f.stat().st_size==plan["selected_bytes"]<=plan["budget_bytes"]
    checked(d,f,plan["pin"])
    rng=random.Random(seed)
    commands={"old":["target/old",d/"base",p,raw],"base":["target/windows",d/"base",p,raw],"next":["target/windows",f,plan["pin"],raw]}
    samples=[]
    for i in range(15):
        order=list(commands)
        rng.shuffle(order)
        samples.append({k:measure(commands[k]) for k in order})
    f.unlink()
    profile(dict(req,stream=0))
    sparse=[]
    for i in range(3):
        row={}
        order=["v091","incremental"]
        rng.shuffle(order)
        for k in order:
            cmd=[q,*args,"--workload",w,"--incremental"] if k=="incremental" else ["target/base",*args]
            start=time.perf_counter_ns()
            r=json.loads(run(*cmd))
            row[k]=time.perf_counter_ns()-start
            checked(d,f,r["pin"])
            f.unlink()
        sparse.append(row)
    print(json.dumps(dict(name=d.name,seed=seed,sha256=hashlib.sha256(raw.read_bytes()).hexdigest(),plan=plan,samples=samples,sparse=sparse)),flush=True)

for seed in [9201,9202]:
    for d in sorted(Path("target").glob("*-README.md"),reverse=seed==9202):
        with tempfile.TemporaryDirectory() as temp:
            bench(d,seed,Path(temp))
