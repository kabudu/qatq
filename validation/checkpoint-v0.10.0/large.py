"""Bounded file operations, macOS. Repeats actual streams to stress I/O."""
from pathlib import Path
import sys, tempfile, hashlib, subprocess, json

src=Path("target/phi-bf16-README.md")
raw=(src/"raw").read_bytes()
assert hashlib.sha256(raw).hexdigest()=="e1aae0a68c67358ca3b7a3f5522dc07ef898b17d428251a13ef1b59db96dfdf9"
size=len(raw)//64
repeat=int(sys.argv[1]) if len(sys.argv)>1 else 24
assert repeat>=1
with tempfile.TemporaryDirectory(dir="target") as tmp:
    d=Path(tmp)
    def run(*args):
        p=subprocess.run(["/usr/bin/time","-l","target/release/qatq","paged",*args],capture_output=True,check=True,text=True)
        stats=p.stderr.splitlines()
        result=json.loads(p.stdout)
        print(args[0],args[-1] if args[-1]=="--reuse-verified-donor" else "default",stats[0].strip(),stats[1].strip(),result.get("file_bytes"),result.get("copied_without_decode"),flush=True)
        return result
    with (d/"raw").open("xb") as f:
        for i in range(64):
            for _ in range(repeat):
                f.write(raw[i*size:i*size+size])
    base=run("pack",d/"raw",d/"px",src/"geometry","8","4")
    pin=base["pin"]
    run("restore",d/"px",pin,d/"full","4")
    subprocess.run(["cmp",d/"raw",d/"full"],check=True)
    (d/"full").unlink()
    (d/"donor").write_bytes(raw)
    donor=run("pack",d/"donor",d/"small",src/"geometry","0","1")
    run("verify",d/"small",donor["pin"],"1")
    for mode in [[],["--reuse-verified","--reuse-verified-donor"]]:
        edit=run("splice",d/"px",pin,d/"edit","7","11",d/"small",donor["pin"],"15","19",*mode)
        run("restore",d/"edit",edit["pin"],d/"updated","4")
        with (d/"updated").open("rb") as f:
            for i in range(64):
                stream=raw[i*size:i*size+size]
                expected=stream[:7*2048]+stream[15*2048:19*2048]+stream[11*2048:]
                assert f.read(size)==expected
                for _ in range(repeat-1):
                    assert f.read(size)==stream
            assert not f.read(1)
        (d/"updated").unlink()
        (d/"edit").unlink()
