"""Run after base.sh, probe.py and build.sh in the validation guide."""
import hashlib
import json
from pathlib import Path
import random
from statistics import median
import subprocess
import tempfile
from time import perf_counter_ns

HERE = Path(__file__).parent
CANDIDATE = "target/release/qatq"


def execute(*args):
    return subprocess.check_output(args)


def timing(cmd, tail=False):
    # Each executable compares every recovered result to the capture.
    lines = execute(*cmd).decode().splitlines()
    assert len(lines) == 4
    samples = [list(map(int, line.split())) for line in lines[1:]]
    if tail:
        return samples[-1][0]
    return [median(values) for values in zip(*samples)]


def bench(d, seed, percent, temp, expected):
    raw = d / "raw"
    digest = hashlib.sha256(raw.read_bytes()).hexdigest()
    assert digest == expected
    src = d / "base"
    pin = (d / "base.pin").read_text()
    profile = temp / "reads"
    profile.write_text('{"full_weight":1,"requests":[{"start":0,"end":8,"weight":9}]}')
    rng = random.Random(seed)
    plans = {}
    full, windows = {}, {}
    opts = {"old": ["target/base"], "new": [CANDIDATE]}
    for key in rng.sample(list(opts), 2):
        out = temp / key
        args = [*opts[key], "optimize", src, out, "--pin", pin,
                "--max-size-overhead", f"{percent}%"]
        if key == "new":
            args += ["--workload", profile]
        start = perf_counter_ns()
        plan = json.loads(execute(*args))
        plan["wall_ns"] = perf_counter_ns() - start
        assert out.stat().st_size == plan["selected_bytes"] <= plan["budget_bytes"]
        plans[key] = plan
        restored = temp / "restored"
        execute("target/base", "restore", out, restored, "--pin", plan["pin"])
        assert restored.read_bytes() == raw.read_bytes()
        restored.unlink()
        bad = temp / "corrupt"
        data = bytearray(out.read_bytes())
        data[-1] ^= 1
        bad.write_bytes(data)
        before = set(temp.iterdir())
        result = subprocess.run([CANDIDATE, "restore", bad, restored, "--pin", plan["pin"]],
                                capture_output=True)
        assert result.returncode > 0 and set(temp.iterdir()) == before
        full[key] = ["target/old" if key == "old" else "target/full", out, plan["pin"], raw]
        windows[key] = ["target/windows", out, plan["pin"], raw]
    for field in ("content_id", "budget_bytes", "smallest_tested_bytes"):
        assert plans["old"][field] == plans["new"][field], (field, d, plans)
    def pairs(cmds, n, tail=False):
        # Randomize within each pair and balance which reader runs first.
        orders = list(range(n))
        rng.shuffle(orders)
        return [{k: timing(cmds[k], tail) for k in (["old","new"] if i%2 else ["new","old"])}
                for i in orders]

    print(json.dumps(dict(name=d.name, seed=seed, percent=percent, sha256=digest,
                          plans=plans, full=pairs(full, 20), windows=pairs(windows, 20),
                          tail=pairs(full, 120, True) if d.name.startswith("qwen-bf16") else [])),
          flush=True)


if __name__ == "__main__":
    captures = [json.loads(line) for line in (HERE / "probe.jsonl").read_text().splitlines()]
    assert len(captures) == 4
    for seed in [9211, 9212]:
        for capture in (captures if seed == 9211 else reversed(captures)):
            for percent in ([0, 2] if seed == 9211 else [2, 0]):
                with tempfile.TemporaryDirectory(dir="target") as td:
                    bench(Path("target") / capture["capture"], seed, percent,
                          Path(td), capture["sha256"])
