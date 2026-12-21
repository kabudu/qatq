"""Run with a v0.9.1 release binary at target/base and the v0.9.1 README captures."""
from pathlib import Path
import json, hashlib, subprocess, struct

for d in sorted(Path("target").glob("*-README.md")):
    g = json.loads((d/"geometry").read_text())
    raw = (d/"raw").read_bytes()
    stride = g["width"] * len(g["heads"]) * 2
    n = len(g["layers"]) * 2
    size = len(raw)//n
    result = dict(capture=d.name, sha256=hashlib.sha256(raw).hexdigest(), tokens=size//stride, streams=n)
    for label, a, b in [("base",0,size), ("head",0,8*stride), ("rest",8*stride,size)]:
        part=b"".join(raw[i+a:i+b] for i in range(0,len(raw),size))
        p=d/label
        if p.exists():
            raise FileExistsError("use a clean probe directory")
        else:
            (d/"part").write_bytes(part)
            r=subprocess.check_output(["target/base","save",d/"part",p,"--geometry",d/"geometry","--optimize","restore","--max-size-overhead","0%"])
            (d/(label+".pin")).write_text(json.loads(r)["pin"])
        pin=(d/(label+".pin")).read_text()
        out=d/"check"
        subprocess.run(["target/base","restore",p,out,"--pin",pin],check=True,stdout=subprocess.DEVNULL)
        assert out.read_bytes()==part
        out.unlink()
        meta,count=struct.unpack_from("<II",p.read_bytes(),8)
        result[label]=p.stat().st_size
        result[label+"_tiles"]=count
    result["split_estimate"]=result["head"]+result["rest"]-16-meta
    print(json.dumps(result),flush=True)
