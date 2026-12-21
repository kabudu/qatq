"""Full-only size control. Old readers independently restore the result."""
import json, subprocess, tempfile
from pathlib import Path

for d in sorted(Path("target").glob("*-README.md")):
    with tempfile.TemporaryDirectory() as temp:
        out=Path(temp)/"new"
        raw=Path(temp)/"raw"
        pin=(d/"base.pin").read_text()
        report=json.loads(subprocess.check_output(["target/release/qatq","optimize",d/"base",out,"--pin",pin,"--efficiency","--max-size-overhead","0%"]))
        subprocess.run(["target/base","restore",out,raw,"--pin",report["pin"]],check=True,stdout=subprocess.DEVNULL)
        assert raw.read_bytes()==(d/"raw").read_bytes()
        assert out.stat().st_size==report["smallest_tested_bytes"]<=report["input_bytes"]
        print(d.name,report["input_bytes"],out.stat().st_size,report["adaptive"])
