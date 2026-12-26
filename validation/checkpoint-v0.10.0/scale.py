"""macOS sparse-file scale test. Use a sparse-capable local volume."""
import json, tempfile, subprocess, sys, shutil
from pathlib import Path
size = int(sys.argv[1]) << 30
with tempfile.TemporaryDirectory(dir="target") as tmp:
    d = Path(tmp)
    shutil.copy2("target/release/qatq",d/"qatq")
    (d/"g").write_text(json.dumps(dict(identity="0"*64, layers=list(range(32)), heads=list(range(8)), width=128,dtype="Bf16")))
    with (d/"zeros").open("xb") as f:
        f.truncate(size)
    assert (d/"zeros").stat().st_blocks * 512 < 1048576
    def call(*args):
        r=subprocess.run(["/usr/bin/time","-l",d/"qatq","paged",*args],capture_output=True,text=True)
        if r.returncode:
            raise RuntimeError(r.stderr)
        print(args[0],r.stdout[:220],r.stderr.splitlines()[:2],flush=True)
        return json.loads(r.stdout)
    p=call("pack",d/"zeros",d/"out",d/"g","8","4")
    assert p["raw_bytes"]==size
    n=call("verify",d/"out",p["pin"],sys.argv[2] if len(sys.argv)>2 else "4")["tokens"]
    assert n*64*2048==size
    call("gather",d/"out",p["pin"],d/"tail",f"63:{n-8}:{n}")
    assert (d/"tail").read_bytes()==bytes(8*2048)
