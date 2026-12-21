"""Run with a v0.9.1 release binary at target/base and the v0.9.1 README captures."""
from pathlib import Path
import json, hashlib, subprocess, struct

inputs=sorted(Path("target").glob("*-README.md"))
expected={row.split()[0]:row.split()[2] for row in Path("validation/checkpoint-v0.9.1/captures.txt").read_text().splitlines() if "-README.md" in row}
assert len(inputs)==4 and {str(d) for d in inputs}==set(expected)
for d in inputs:
    g = json.loads((d/"geometry").read_text())
    raw = (d/"raw").read_bytes()
    assert hashlib.sha256(raw).hexdigest()==expected[str(d)]
    stride = g["width"] * len(g["heads"]) * 2
    n = len(g["layers"]) * 2
    size = len(raw)//n
    result = dict(capture=d.name, sha256=hashlib.sha256(raw).hexdigest(), tokens=size//stride, streams=n)
    for label, a, b in [("base",0,size), ("head",0,8*stride), ("rest",8*stride,size)]:
        part=b"".join(raw[i+a:i+b] for i in range(0,len(raw),size))
        p=d/label
        if any(x.exists() for x in [p,d/(label+".pin"),d/"check"]):
            raise FileExistsError("use a clean probe directory")
        else:
            with (d/"part").open("xb") as part_file:
                part_file.write(part)
            r=subprocess.check_output(["target/base","save",d/"part",p,"--geometry",d/"geometry","--optimize","restore","--max-size-overhead","0%"])
            (d/(label+".pin")).write_text(json.loads(r)["pin"])
        pin=(d/(label+".pin")).read_text()
        out=d/"check"
        subprocess.run(["target/base","restore",p,out,"--pin",pin],check=True,stdout=subprocess.DEVNULL)
        assert out.read_bytes()==part
        out.unlink()
        (d/"part").unlink()
        meta,count=struct.unpack_from("<II",p.read_bytes(),8)
        result[label]=p.stat().st_size
        result[label+"_tiles"]=count
    result["split_estimate"]=result["head"]+result["rest"]-16-meta
    print(json.dumps(result),flush=True)
