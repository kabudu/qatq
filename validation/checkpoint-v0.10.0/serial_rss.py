"""macOS resident memory for all matched plans and a >2 GiB nonzero restore."""
import json
from pathlib import Path
import shutil
import subprocess
import tempfile


def run(*args):
    p = subprocess.run(["/usr/bin/time", "-l", exe, "paged", *args],
                       capture_output=True, check=True, text=True)
    rss = next(int(line.split()[0]) for line in p.stderr.splitlines()
               if "maximum resident set size" in line)
    assert 0 < rss < 256 * 1024**2
    return json.loads(p.stdout), rss


def restore(raw, pin):
    _, rss = run("restore", d/"px", pin, d/"copy", "1")
    subprocess.run(["cmp", raw, d/"copy"], check=True)
    print(raw.parent.name if raw != d/"raw" else "repeated-phi", raw.stat().st_size,
          "exact, restore RSS bytes", rss, flush=True)
    (d/"copy").unlink()
    (d/"px").unlink()


with tempfile.TemporaryDirectory(dir="target") as tmp:
    d = Path(tmp)
    exe = d/"qatq"
    shutil.copy2("target/release/qatq", exe)
    refs = Path(__file__).with_name("planner.jsonl").read_text().splitlines()
    assert len(refs) == 8
    for r in map(json.loads, refs):
        src = Path("target") / r["name"]
        (d/"profile").write_text(json.dumps(r["workload"]))
        plan, _ = run("plan", src/"raw", d/"px", src/"geometry", d/"profile", "8", "1",
                      str(r["budget"]))
        assert plan == r["plan"]
        restore(src/"raw", plan["pin"])
    src = Path("target/phi-bf16-README.md")
    raw = (src/"raw").read_bytes()
    stride = len(raw) // 64
    with (d/"raw").open("xb") as f:
        for i in range(64):
            block = raw[i*stride:(i+1)*stride]
            for _ in range(101):
                f.write(block)
    assert (d/"raw").stat().st_size > 2 << 30
    pack, _ = run("pack", d/"raw", d/"px", src/"geometry", "8", "4")
    restore(d/"raw", pack["pin"])
