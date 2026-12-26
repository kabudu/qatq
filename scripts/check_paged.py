"""Execute the published paged cookbook in a fresh private directory."""
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

root = Path(__file__).resolve().parents[1]
binary = Path(sys.argv[1]).resolve(strict=True)
assert binary.name == "qatq"
env = dict(os.environ, PATH=str(binary.parent) + os.pathsep + os.environ["PATH"])
blocks = re.findall(r"```sh\n(.*?)\n```", (root/"docs/PAGED.md").read_text(), re.S)
assert len(blocks) == 4
with tempfile.TemporaryDirectory() as work:
    result = subprocess.check_output(["sh", "-ec", "\n".join(blocks)], cwd=work, env=env)
    reports = [json.loads(line) for line in result.splitlines()]
    assert any(r.get("changed_tiles") == 1 for r in reports)
    assert any(r.get("verified") and r.get("tokens") == 65544 for r in reports)
    assert (Path(work)/"selected.raw").stat().st_size == 80
    if len(sys.argv)>2:
        pin = json.loads((Path(work)/"session.json").read_text())["pin"]
        msg = subprocess.check_output([sys.argv[2], Path(work)/"session.px", pin],text=True)
        assert "(64 bytes)" in msg
print("Paged cookbook passed")
