"""macOS resident-memory control on repeated Phi BF16 streams, no timing claims."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

src = Path("target/phi-bf16-README.md")
raw = (src/"raw").read_bytes()
assert hashlib.sha256(raw).hexdigest()=="e1aae0a68c67358ca3b7a3f5522dc07ef898b17d428251a13ef1b59db96dfdf9"
stream=len(raw)//64
tokens=24*stream//2048
with tempfile.TemporaryDirectory(dir="target") as tmp:
    d=Path(tmp)
    exe=d/"qatq"
    shutil.copy2("target/release/qatq",exe)
    with (d/"raw").open("xb") as f:
        for i in range(64):
            for _ in range(24):
                f.write(raw[i*stream:(i+1)*stream])
    profile=dict(full_weight=1,requests=[
        dict(start=0,end=8,weight=4),dict(start=37,end=50,weight=2),
        dict(start=tokens-32,end=tokens,weight=3)])
    (d/"profile").write_text(json.dumps(profile))
    def run(*args):
        p=subprocess.run(["/usr/bin/time","-l",exe,"paged",*args],check=True,capture_output=True,text=True)
        rss=next(int(line.split()[0]) for line in p.stderr.splitlines() if "maximum resident set size" in line)
        assert 0<rss<256*1024**2
        print(args[0],"RSS bytes",rss,p.stdout.strip() if args[0]=="plan" else "verified by cmp below",flush=True)
        return json.loads(p.stdout)
    r=run("plan",d/"raw",d/"px",src/"geometry",d/"profile","8","4")
    assert (d/"px").stat().st_size==r["file_bytes"]<=r["baseline_bytes"]
    run("restore",d/"px",r["pin"],d/"copy","4")
    subprocess.run(["cmp",d/"raw",d/"copy"],check=True)
    print("Exact full restore")
