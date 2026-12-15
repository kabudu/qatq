"""Run the POSIX examples in START_HERE in an isolated folder with the chosen build."""
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

root = Path(__file__).resolve().parents[1]
binary = Path(sys.argv[1]).resolve()
assert binary.is_file() and binary.name == "qatq"
env = dict(os.environ, PATH=str(binary.parent) + os.pathsep + os.environ["PATH"])
guide = (root / "docs/START_HERE.md").read_text()
blocks = re.findall(r"```sh\n(.*?)\n```", guide, re.S)
assert len(blocks) == 5
with tempfile.TemporaryDirectory() as work:
    subprocess.run(["sh", "-ec", "\n".join(blocks)], cwd=work, env=env, check=True)
    for name in ("exact.raw", "old.raw", "recovered.raw", "tensor.raw"):
        assert (Path(work) / name).read_bytes() == bytes(range(8))
    assert not (Path(work) / "candidate.qkv").exists()
    assert json.loads((Path(work) / "layout.json").read_text()) == json.loads(
        subprocess.check_output([binary, "save", "--example-layout"])
    )
for shell in ("bash", "zsh"):
    import shutil
    if shutil.which(shell):
        script = subprocess.check_output([binary, "completions", shell])
        subprocess.run([shell, "-n"], input=script, check=True)
print("First-use examples passed")
