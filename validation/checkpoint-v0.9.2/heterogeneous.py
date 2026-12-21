"""Synthetic controls with known entropy transitions. Excludes model claims."""
from pathlib import Path
import subprocess, random, tempfile, json
def call(*args):
    return json.loads(subprocess.check_output(args))

for width in [16,128,512]:
    with tempfile.TemporaryDirectory() as td:
        d=Path(td)
        rng=random.Random(9203)
        raw=b"".join(rng.randbytes(128*width)+b"".join(bytes((x,63)) for x in rng.randbytes(64*width)) for _ in range(8))
        (d/"raw").write_bytes(raw)
        (d/"g").write_text(json.dumps(dict(identity="0"*64,dtype="F16",layers=[0],heads=[0],width=width)))
        label=["--max-size-overhead","0%"]
        p=call("target/base","save",d/"raw",d/"source","--geometry",d/"g","--optimize","restore",*label)["pin"]
        r=call("target/release/qatq","optimize",d/"source",d/"planned","--pin",p,"--efficiency",*label)
        call("target/base","equivalent",d/"source",d/"planned","--pin",p,"--other-pin",r["pin"])
        print(width,r["adaptive"],r["input_bytes"],r["selected_bytes"])
# A separate redundancy control, identical random token runs straddling
# the old 128-row cuts. This is deliberately constructed, not model data.
for repeat in [0,8,32]:
    with tempfile.TemporaryDirectory() as td:
        d=Path(td)
        rng=random.Random(9230)
        raw=bytearray(rng.randbytes(2*512*128))
        if repeat:
            for i in [128,256,384,640,768,896]:
                a=i*128
                raw[a:a+128*repeat]=raw[a-128*repeat:a]
        (d/"raw").write_bytes(raw)
        (d/"g").write_text(json.dumps(dict(identity="0"*64,dtype="Bf16",layers=[0],heads=[0],width=64)))
        label=["--max-size-overhead","0%"]
        p=call("target/base","save",d/"raw",d/"source","--geometry",d/"g","--optimize","restore",*label)["pin"]
        r=call("target/release/qatq","optimize",d/"source",d/"planned","--pin",p,"--efficiency",*label)
        call("target/base","equivalent",d/"source",d/"planned","--pin",p,"--other-pin",r["pin"])
        print("repeat",repeat,r["adaptive"],r["input_bytes"],r["selected_bytes"])
