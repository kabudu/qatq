"""Compare payloads and encoder coverage for one targeted record."""
import json, struct, subprocess, tempfile
from pathlib import Path

def payloads(path):
    data=path.read_bytes()
    meta,n=struct.unpack_from("<II",data,8)
    pos=16+meta+72*n
    for i in range(n):
        length=struct.unpack_from("<I",data,20+meta+72*i)[0]
        yield data[pos:pos+length]
        pos+=length
    assert pos==len(data)

for d in sorted(Path("target").glob("*-README.md")):
    with tempfile.TemporaryDirectory() as temp:
        q="target/release/qatq"
        out=Path(temp)/"out"
        pin=(d/"base.pin").read_text()
        profile=Path(temp)/"profile"
        profile.write_text('{"full_weight":1,"requests":[{"stream":0,"start":0,"end":8,"weight":9}]}')
        report=json.loads(subprocess.check_output([q,"optimize",d/"base",out,"--pin",pin,"--workload",profile,"--incremental"]))
        old=list(payloads(d/"base"))
        new=list(payloads(out))
        assert old[1:]==new[1:] and report["untried_tiles"]==len(old)-1
        subprocess.run(["target/base","equivalent",d/"base",out,"--pin",pin,"--other-pin",report["pin"]],check=True,stdout=subprocess.DEVNULL)
        print(d.name,len(old),report["untried_tiles"],report["untried_raw_bytes"],report["raw_bytes"])
