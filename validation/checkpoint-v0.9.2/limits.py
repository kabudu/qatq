"""Exercise the 64 MiB, 4096 record and 256 request limits together."""
import sys, random, subprocess, json, tempfile, resource
from pathlib import Path
with tempfile.TemporaryDirectory() as temp:
    d=Path(temp)
    q="target/release/qatq"
    (d/"geometry").write_text(json.dumps(dict(identity="a"*64,dtype="F16",layers=list(range(16)),heads=[0],width=64)))
    with (d/"raw").open("wb") as f:
        if "--random" in sys.argv:
            rng=random.Random(9205)
            for _ in range(64):
                f.write(rng.randbytes(1<<20))
        else:
            f.truncate(64<<20)
    pin=json.loads(subprocess.check_output(["target/base","save",d/"raw",d/"base","--geometry",d/"geometry","--optimize","restore"]))["pin"]
    requests=[dict(start=i,end=i+1,weight=4294967295) for i in range(256)]
    args=[q,"optimize",d/"base",d/"out","--pin",pin,"--workload",d/"profile","--max-size-overhead","0%"]
    for count in (257,256):
        (d/"profile").write_text(json.dumps(dict(full_weight=4294967295,requests=(requests+[requests[0]])[:count])))
        r=subprocess.run(args,capture_output=True)
        if count==257:
            assert r.returncode>0 and not (d/"out").exists()
        else:
            assert r.returncode==0,r.stderr
            result=json.loads(r.stdout)
            assert result["tiles"]==4096 and result["raw_bytes"]==64<<20 and result["selected_bytes"]==result["budget_bytes"]
            print("max profile fallback",result["tiles"],"peak child RSS (platform units)",resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
            subprocess.run(["target/base","equivalent",d/"base",d/"out","--pin",pin,"--other-pin",result["pin"]],check=True)
