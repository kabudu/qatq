"""Adversarial CLI lifecycle on an existing baseline and a repacked file."""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

q="target/release/qatq"
d=Path("target/qwen-f16-README.md")
src=d/"base"
pin=(d/"base.pin").read_text()
out=Path(sys.argv[1])
other=json.loads(Path(sys.argv[2]).read_text())["pin"]

def call(*args,fail=False):
    before=set(tmp.iterdir())
    r=subprocess.run([q,*args],capture_output=True)
    if fail:
        assert r.returncode>0 and not r.stdout and before==set(tmp.iterdir()),(args,r)
    else:
        assert r.returncode==0,r
        return json.loads(r.stdout)

with tempfile.TemporaryDirectory() as temp:
    tmp=Path(temp)
    bad=tmp/"bad"
    data=bytearray(out.read_bytes())
    data[-1]^=1
    bad.write_bytes(data)
    window=["--stream","47","--start","7","--end","164"]
    for name,scope in [("full",[]),("part",window)]:
        a,b=tmp/("a"+name),tmp/("b"+name)
        left=call("identity",src,"--pin",pin,"--receipt",a,*scope)
        right=call("identity",out,"--pin",other,"--receipt",b,*scope)
        assert left["content_id"]==right["content_id"]
        proof=["equivalent","--proof",a,b,"--pin",left["receipt_pin"],"--other-pin",right["receipt_pin"]]
        assert call(*proof,*scope)["payloads_checked"] is False
        call(*proof,*([] if scope else window),fail=True)
        call(*proof[:5],pin,*proof[6:],*scope,fail=True)
        call("identity",bad,"--pin",other,"--receipt",tmp/"failure",*scope,fail=True)
        call("identity",out,"--pin",other,"--receipt",b,*scope,fail=True)
        b.write_bytes(a.read_bytes()+b" ")
        call(*proof,*scope,fail=True)
    assert call("identity",bad,"--pin",other,"--stream","0","--start","0","--end","8")["window"]["stream"]==0
    call("window",bad,tmp/"failure","--pin",other,*window,fail=True)
    call("window",out,tmp/"ok","--pin",other,*window)
    assert (tmp/"ok").read_bytes()==(d/"raw").read_bytes()[-157*256:]
    for end in ["7","6","165","-1","18446744073709551615"]:
        call("window",out,tmp/"failure","--pin",other,*window[:-1],end,fail=True)
    for profile in ["{}","0"*65537,'{"full_weight":0,"requests":[]}', '{"full_weight":1,"requests":[{"weight":1,"start":0,"end":165}]}','{"full_weight":1,"requests":[],"extra":0}']:
        (tmp/"profile").write_text(profile)
        call("optimize",src,tmp/"failure","--pin",pin,"--workload",tmp/"profile",fail=True)
    (tmp/"profile").write_text('{"full_weight":1,"requests":[]}')
    call("optimize",src,tmp/"failure","--pin","0"*64,"--workload",tmp/"profile",fail=True)
    print("CLI receipts, scope, payload isolation, malformed profiles and windows passed")
    for damaged in (data[:12],data[:-19],bytearray(out.read_bytes()),bytearray(out.read_bytes())):
        if len(damaged)==len(data):
            pos=17 if not (tmp/"seen").exists() else len(data)//2
            (tmp/"seen").touch()
            damaged[pos]^=1
        bad.write_bytes(damaged)
        call("identity",bad,"--pin",other,"--receipt",tmp/"failure",fail=True)
        call("optimize",bad,tmp/"failure","--pin",other,"--workload",tmp/"profile",fail=True)
    print("Header, middle payload and truncation failures left no output")
    dictionary=tmp/"shared"
    dp=call("dictionary","train",src,dictionary,"--pin",pin)["dictionary_pin"]
    file=tmp/"qd"
    call("optimize",src,file,"--pin",pin,"--dictionary",dictionary,"--dictionary-pin","0"*64,fail=True)
    result=call("optimize",src,file,"--pin",pin,"--dictionary",dictionary,"--dictionary-pin",dp,"--max-size-overhead","0%")
    qp=result["pin"]
    opts=["--pin",qp,"--dictionary",dictionary]
    receipt=call("identity",file,*opts,"--receipt",tmp/"qr")
    original=call("identity",src,"--pin",pin,"--receipt",tmp/"lp")
    assert call("equivalent","--proof",tmp/"qr",tmp/"lp","--pin",receipt["receipt_pin"],"--other-pin",original["receipt_pin"])["committed_equivalent"]
    damaged=bytearray(file.read_bytes())
    damaged[-1]^=1
    bad.write_bytes(damaged)
    call("identity",bad,*opts,"--receipt",tmp/"failure",fail=True)
    dictionary.write_bytes(dictionary.read_bytes()[:-1])
    call("identity",file,*opts,"--receipt",tmp/"failure",fail=True)
    print("LP01 and experimental QD01 commitments match, damaged payload and dictionary rejected")
