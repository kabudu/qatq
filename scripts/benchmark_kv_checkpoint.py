#!/usr/bin/env python3
"""Exercise real llama.cpp checkpoints and compare local transfer workflows."""

import argparse
import hashlib
import http.client
import http.server
import json
import math
import os
import re
import selectors
import shlex
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

ADAPTER = Path(__file__).resolve().parents[1] / "adapters" / "llama-cpp"
FIXED_BLOCK = 64 * 1024


def sha(data):
    return hashlib.sha256(data).hexdigest()


def file_sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def run(*args, timed=False):
    if timed and sys.platform == "darwin":
        args = ("/usr/bin/time", "-l", *args)
    outcome = subprocess.run(args, capture_output=True, timeout=120)
    if outcome.returncode:
        raise RuntimeError(f"{args[0]} exited {outcome.returncode}: {outcome.stderr.decode(errors='replace')}")
    peak = re.search(rb"^\s*(\d+)\s+maximum resident set size", outcome.stderr, re.M)
    return outcome.stdout, int(peak[1]) if peak else None


def replay(args, path):
    start = time.perf_counter_ns()
    with subprocess.Popen(
        [args.replay, "load", args.model, args.dtype, args.prompt, path],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
    ) as worker:
        with selectors.DefaultSelector() as ready:
            ready.register(worker.stdout, selectors.EVENT_READ)
            if not ready.select(120):
                worker.kill()
                raise TimeoutError("first resumed token exceeded 120 seconds")
        first = worker.stdout.readline()
        elapsed = time.perf_counter_ns() - start
        try:
            remaining, _ = worker.communicate(timeout=120)
        except subprocess.TimeoutExpired:
            worker.kill()
            raise
        if worker.returncode or first + remaining != args.tokens.read_bytes():
            raise RuntimeError(f"replay differs from uninterrupted tokens for {path}")
    return elapsed


def setup(args, root):
    identity = root / "identity.json"
    stores = {}
    snapshots = {"base": args.base, "target": args.target}
    if args.delta_base:
        snapshots["delta"] = args.delta_base
    for label, path in snapshots.items():
        layout = root / f"{label}.json"
        manifest = root / f"{label}.manifest"
        store = root / f"{label}-store"
        payload, _ = run(sys.executable, ADAPTER / "checkpoint_layout.py", path,
                         "--model-sha256", args.model_sha256)
        layout.write_bytes(payload)
        if label == "base":
            identity.write_text(json.dumps(json.loads(payload)["identity"]))
        begin = time.perf_counter_ns()
        digest, _ = run(args.qatq, "checkpoint", "pack", layout, path, store, manifest)
        stores[label] = (store, manifest, digest.decode().strip(), time.perf_counter_ns() - begin)
    return stores, identity


def rsync_bytes(out):
    total = 0
    for term in (b"sent", b"received"):
        match = re.search(rb"^Total " + term + rb"(?: bytes)?: ([\d,]+)", out, re.M)
        if not match:
            raise RuntimeError("could not read rsync byte counters")
        total += int(match[1].replace(b",", b""))
    return total


def transfer(args, kind, stores, identity, legacy, dest, output):
    base_store = stores["base"][0]
    src, manifest, digest, _ = stores["target"]
    if kind.startswith("checkpoint"):
        receiver = dest / "store"
        if kind == "checkpoint-warm":
            shutil.copytree(base_store, receiver, copy_function=os.link)
        received_manifest = dest / "manifest"
        start = time.perf_counter_ns()
        shutil.copyfile(manifest, received_manifest)
        invocation = [received_manifest, digest, identity]
        out, peak = run(args.qatq, "checkpoint", "recover", *invocation, src, receiver, output, timed=True)
        transferred = int(out.decode().split("(")[1].split()[0]) + received_manifest.stat().st_size
        return transferred, start, peak
    if kind == "qatc-full":
        transferred_file = dest / "legacy.qatc"
        start = time.perf_counter_ns()
        shutil.copyfile(legacy, transferred_file)
        _, peak = run(args.legacy, "decode", transferred_file, output, timed=True)
        return legacy.stat().st_size, start, peak
    if kind.startswith("rsync"):
        if kind == "rsync-warm":
            shutil.copyfile(args.base, output)
        start = time.perf_counter_ns()
        stats, peak = run("rsync", "--no-whole-file", "--ignore-times", "--stats", args.target, output, timed=True)
        return rsync_bytes(stats), start, peak
    # Generic content-based fixed blocks over the exact same native state bytes.
    start = time.perf_counter_ns()
    basis = {}
    if kind == "fixed-warm":
        with args.base.open("rb") as file:
            for block in iter(lambda: file.read(FIXED_BLOCK), b""):
                basis[sha(block)] = block
    wire = 0
    with args.target.open("rb") as src, output.open("wb") as restored:
        for block in iter(lambda: src.read(FIXED_BLOCK), b""):
            signature = sha(block)
            cached = basis.get(signature)
            wire += 32
            if cached is None:
                wire += len(block)
            restored.write(cached if cached is not None else block)
    return wire, start, None


def residual(args, stores):
    def spans(state, manifest):
        with state.open("rb") as data:
            for block in json.loads(manifest.read_bytes())["blocks"]:
                desc = block["span"]
                raw = data.read(desc["len"])
                if desc["dtype"] != "bytes":
                    yield (desc["name"], desc["first_token"], desc["token_count"], desc["dtype"]), raw, block["digest"]

    src, manifest, _, _ = stores["target"]
    basis = {key: (raw, digest) for key, raw, digest in spans(
        args.delta_base or args.base, stores["delta" if args.delta_base else "base"][1]
    )}
    sizes = dict(candidates=0, wins_after_base_digest=0, regular_bytes=0, hybrid_bytes=0)
    for key, raw, digest in spans(args.target, manifest):
        previous = basis.get(key)
        if previous is None or previous[1] == digest or len(previous[0]) != len(raw):
            continue
        base, _ = previous
        encoded = bytes(a ^ b for a, b in zip(raw, base))
        compressed = subprocess.run(["zstd", "-q", "-3", "-c"], input=encoded,
                                    capture_output=True, check=True, timeout=30).stdout
        decoded = subprocess.run(["zstd", "-q", "-d", "-c"], input=compressed,
                                 capture_output=True, check=True, timeout=30).stdout
        if bytes(a ^ b for a, b in zip(decoded, base)) != raw:
            raise RuntimeError("XOR experiment did not round-trip")
        baseline = (src / digest).stat().st_size
        delta = len(compressed) + 32 + 1
        sizes["candidates"] += 1
        sizes["wins_after_base_digest"] += int(delta < baseline)
        sizes["regular_bytes"] += baseline
        sizes["hybrid_bytes"] += min(delta, baseline)
    return sizes


def interrupt(args, stores, identity, root):
    src, manifest, digest, _ = stores["target"]
    remote = root / "network-store"
    receiver = root / "network-receiver"
    remote.mkdir()
    invocation = [manifest, digest, identity]
    ids, _ = run(args.qatq, "checkpoint", "missing", *invocation, receiver)
    identifiers = ids.decode().splitlines()
    fault_at = max(1, len(identifiers) // 2)
    verified = set()
    payload = 0

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            object_id = self.path[1:]
            if not re.fullmatch(r"[a-f0-9]{64}", object_id) or not (src / object_id).is_file():
                self.send_error(404)
                return
            data = (src / object_id).read_bytes()
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            if self.server.fault == object_id:
                data = data[:len(data) // 2]
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    def get_many(server, items):
        nonlocal payload
        for object_id in items:
            connection = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=8)
            try:
                connection.request("GET", "/" + object_id)
                response = connection.getresponse()
                if response.status != 200:
                    raise RuntimeError("checkpoint HTTP fixture response was not successful")
                try:
                    data = response.read()
                except http.client.IncompleteRead as exc:
                    payload += len(exc.partial)
                    return False
                payload += len(data)
                (remote / object_id).write_bytes(data)
            finally:
                connection.close()
        return True

    with http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        server.fault = identifiers[fault_at]
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            start = time.perf_counter_ns()
            if get_many(server, identifiers):
                raise RuntimeError("injected connection loss did not occur")
            pull = subprocess.run([args.qatq, "checkpoint", "pull", *invocation, remote, receiver],
                                  capture_output=True, timeout=120)
            if pull.returncode == 0 or server.fault not in pull.stderr.decode():
                raise RuntimeError("incomplete transfer should stop at missing object")
            verified.update(path.name for path in receiver.iterdir())
            pending, _ = run(args.qatq, "checkpoint", "missing", *invocation, receiver)
            remaining = pending.decode().splitlines()
            if verified.intersection(remaining) or len(verified) != fault_at:
                raise RuntimeError("already verified blocks must be retained and skipped")
            server.fault = None
            if not get_many(server, remaining):
                raise RuntimeError("retry did not finish")
            run(args.qatq, "checkpoint", "pull", *invocation, remote, receiver)
            output = root / "retried.state"
            run(args.qatq, "checkpoint", "restore", *invocation, receiver, output)
            restore_ns = time.perf_counter_ns() - start
            if file_sha(output) != file_sha(args.target):
                raise RuntimeError("interrupted restore did not reproduce native state")
            token_ns = replay(args, output)
        finally:
            server.shutdown()
            worker.join(timeout=10)
    return dict(verified_before_retry=len(verified), resumed_objects=len(remaining), payload_bytes=payload,
                manifest_bytes=manifest.stat().st_size, restore_ns=restore_ns,
                time_to_resumed_token_ns=restore_ns + token_ns)


def constrained(args, stores, identity, legacy, root, target_digest):
    rsh = shlex.join((sys.executable, str(Path(__file__).resolve()), "--rsync-relay", str(args.bwlimit)))
    link = ("-e", rsh, "--timeout=20")

    def remote(path):
        return "checkpoint-link:" + str(path)
    results = {}
    for key in ("checkpoint-warm", "qatc-full", "rsync-warm", "rsync-warm-z"):
        folder = root / key
        folder.mkdir()
        output = folder / "restored.state"
        if key == "checkpoint-warm":
            src, manifest, digest, _ = stores["target"]
            receiver = folder / "receiver"
            shutil.copytree(stores["base"][0], receiver, copy_function=os.link)
            incoming = folder / "incoming"
            incoming.mkdir()
            listing = folder / "objects"
            received_manifest = folder / "manifest"
            start = time.perf_counter_ns()
            stats, _ = run("rsync", *link, "--whole-file", "--stats", remote(manifest), received_manifest)
            pending, _ = run(args.qatq, "checkpoint", "missing", received_manifest, digest, identity, receiver)
            listing.write_bytes(pending)
            bulk, _ = run("rsync", *link, "--whole-file", "--stats",
                          f"--files-from={listing}", remote(src) + "/", incoming)
            _, peak = run(args.qatq, "checkpoint", "recover", received_manifest, digest, identity,
                          incoming, receiver, output, timed=True)
            wire = rsync_bytes(stats) + rsync_bytes(bulk)
        elif key == "qatc-full":
            transferred = folder / "full.qatc"
            start = time.perf_counter_ns()
            bulk, _ = run("rsync", *link, "--whole-file", "--stats", remote(legacy), transferred)
            _, peak = run(args.legacy, "decode", transferred, output, timed=True)
            wire = rsync_bytes(bulk)
        else:
            shutil.copyfile(args.base, output)
            start = time.perf_counter_ns()
            options = ["--compress"] if key.endswith("-z") else []
            stats, peak = run("rsync", *link, "--ignore-times", "--no-whole-file",
                              "--stats", *options, remote(args.target), output, timed=True)
            wire = rsync_bytes(stats)
        restore_ns = time.perf_counter_ns() - start
        if file_sha(output) != target_digest:
            raise RuntimeError(f"constrained transfer did not reproduce native state for {key}")
        results[key] = dict(wire_bytes=wire, restore_ns=restore_ns,
                            time_to_resumed_token_ns=restore_ns + replay(args, output),
                            transfer_process_peak_rss_bytes=peak)
    return results


def checkpoint_delta_comparison(args, stores, identity, root):
    basis_store, basis_manifest, basis_digest, _ = stores["delta" if args.delta_base else "base"]
    sources = {}
    for mode in ("independent", "delta"):
        source = root / f"{mode}-comparison-store"
        shutil.copytree(basis_store, source, copy_function=os.link)
        manifest = root / f"{mode}-comparison.manifest"
        command = ("pack-delta", basis_manifest, basis_digest) if mode == "delta" else ("pack",)
        start = time.perf_counter_ns()
        digest, _ = run(args.qatq, "checkpoint", command[0], root / "target.json", args.target,
                        source, manifest, *command[1:])
        pack_ns = time.perf_counter_ns() - start
        sources[mode] = (source, manifest, digest.decode().strip(), pack_ns)
    expected = file_sha(args.target)
    modes = list(sources)
    results = {mode: [] for mode in modes}
    for iteration in range(args.runs):
        for mode in modes[iteration % len(modes):] + modes[:iteration % len(modes)]:
            source, manifest, digest, pack_ns = sources[mode]
            invocation = [manifest, digest, identity]
            with tempfile.TemporaryDirectory(dir=root) as scratch:
                folder = Path(scratch)
                receiver, incoming, output = (folder / name for name in ("receiver", "incoming", "restored"))
                shutil.copytree(basis_store, receiver, copy_function=os.link)
                incoming.mkdir()
                start = time.perf_counter_ns()
                payload, _ = run(args.qatq, "checkpoint", "plan", *invocation, source, receiver)
                plan_ns = time.perf_counter_ns() - start
                plan = json.loads(payload)
                delivery_start = time.perf_counter_ns()
                received_manifest = folder / "manifest"
                wire_bytes = None
                if args.bwlimit:
                    listing = folder / "objects"
                    listing.write_text("".join(item["name"] + "\n" for item in plan["objects"]))
                    rsh = shlex.join((sys.executable, str(Path(__file__).resolve()),
                                      "--rsync-relay", str(args.bwlimit)))
                    link = ("-e", rsh, "--timeout=20", "--whole-file", "--stats")
                    stats, _ = run("rsync", *link, f"checkpoint-link:{manifest}", received_manifest)
                    wire_bytes = rsync_bytes(stats)
                    if plan["objects"]:
                        stats, _ = run("rsync", *link, f"--files-from={listing}",
                                       f"checkpoint-link:{source}/", incoming)
                        wire_bytes += rsync_bytes(stats)
                else:
                    shutil.copyfile(manifest, received_manifest)
                    for item in plan["objects"]:
                        shutil.copyfile(source / item["name"], incoming / item["name"])
                delivery_ns = time.perf_counter_ns() - delivery_start
                invocation = [received_manifest, digest, identity]
                start = time.perf_counter_ns()
                report, peak = run(args.qatq, "checkpoint", "recover", *invocation, incoming, receiver, output, timed=True)
                restore_ns = time.perf_counter_ns() - start
                received_bytes = int(report.decode().split("(")[1].split()[0])
                if received_bytes != plan["encoded_bytes"] or file_sha(output) != expected:
                    raise RuntimeError(f"delta benchmark plan or restored bytes differ for {mode}")
                token_ns = replay(args, output)
                local_output = folder / "local-restore"
                start = time.perf_counter_ns()
                run(args.qatq, "checkpoint", "restore", *invocation, receiver, local_output)
                local_restore_ns = time.perf_counter_ns() - start
                if file_sha(local_output) != expected:
                    raise RuntimeError(f"local restore differs for {mode}")
                results[mode].append(dict(
                    incremental_storage_bytes=sum(p.stat().st_size for p in source.iterdir()
                                                  if not (basis_store / p.name).exists()) + manifest.stat().st_size,
                    payload_bytes=received_bytes + manifest.stat().st_size,
                    delta_objects=sum(obj["name"].endswith(".delta") for obj in plan["objects"]),
                    reusable_blocks=plan["reusable_blocks"], pack_ns=pack_ns, plan_ns=plan_ns,
                    recover_ns=restore_ns, local_restore_ns=local_restore_ns,
                    delivery_ns=delivery_ns, wire_bytes=wire_bytes,
                    transfer_and_recover_ns=delivery_ns + restore_ns,
                    recover_peak_rss_bytes=peak, replay_first_token_ns=token_ns,
                ))
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("qatq", "replay", "model", "base", "target", "prompt", "tokens", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--legacy", type=Path, help="required for the complete v0.5 comparison")
    p.add_argument("--checkpoint-delta-only", action="store_true",
                   help="compare v1 and v2 objects against the same verified warm receiver")
    p.add_argument("--model-sha256", required=True)
    p.add_argument("--delta-base", type=Path)
    p.add_argument("--bwlimit", type=int, default=0, help="additional rsync-batched tests at KiB/s")
    p.add_argument("--dtype", choices=("f16", "bf16"), required=True)
    p.add_argument("--runs", type=int, default=5)
    args = p.parse_args()
    if not args.checkpoint_delta_only and args.legacy is None:
        p.error("--legacy is required without --checkpoint-delta-only")
    if args.bwlimit < 0:
        p.error("--bwlimit must be nonnegative")
    if args.runs < 1:
        p.error("--runs must be positive")
    with tempfile.TemporaryDirectory(dir=args.output.resolve().parent) as scratch:
        root = Path(scratch)
        stores, identity = setup(args, root)
        if args.checkpoint_delta_only:
            comparison = checkpoint_delta_comparison(args, stores, identity, root)
            args.output.write_text(json.dumps(dict(
                model_sha256=args.model_sha256, dtype=args.dtype, raw_bytes=args.target.stat().st_size,
                runs=args.runs, samples=comparison,
            ), indent=2) + "\n")
            return
        legacy = root / "full.qatc"
        run(args.legacy, "encode-chunked", "--max-values-per-chunk", "65536", args.target, legacy)
        target_digest = file_sha(args.target)
        names = ["checkpoint-cold", "checkpoint-warm", "qatc-full", "rsync-cold", "rsync-warm",
                 "fixed-cold", "fixed-warm"]
        raw = {key: [] for key in names}
        for iteration in range(args.runs):
            for i in range(len(names)):
                key = names[(iteration + i) % len(names)]
                with tempfile.TemporaryDirectory(dir=root) as trial:
                    folder = Path(trial)
                    output = folder / "restored.state"
                    transferred, start, peak = transfer(args, key, stores, identity, legacy, folder, output)
                    restore_ns = time.perf_counter_ns() - start
                    if file_sha(output) != target_digest:
                        raise RuntimeError(f"restored native bytes differ for {key}")
                    token_ns = replay(args, output)
                    raw[key].append(dict(payload_bytes=transferred, restore_ns=restore_ns,
                                         time_to_resumed_token_ns=restore_ns + token_ns,
                                         transfer_process_peak_rss_bytes=peak))
        summary = {}
        for key, rows in raw.items():
            elapsed = sorted(row["time_to_resumed_token_ns"] for row in rows)
            summary[key] = dict(payload_bytes=rows[0]["payload_bytes"],
                                median_restore_ns=statistics.median(row["restore_ns"] for row in rows),
                                median_time_to_resumed_token_ns=statistics.median(elapsed),
                                p95_time_to_resumed_token_ns=elapsed[math.ceil(len(elapsed) * 0.95) - 1],
                                max_measured_transfer_process_rss_bytes=max(
                                    (row["transfer_process_peak_rss_bytes"] for row in rows
                                     if row["transfer_process_peak_rss_bytes"] is not None), default=None))
        args.output.write_text(json.dumps(dict(
            model_sha256=args.model_sha256, dtype=args.dtype, raw_bytes=args.target.stat().st_size,
            runs=args.runs, samples=raw, summary=summary, xor=residual(args, stores),
            interrupted=interrupt(args, stores, identity, root),
            bwlimit_kib_per_second=args.bwlimit,
            constrained=constrained(args, stores, identity, legacy, root, target_digest) if args.bwlimit else {},
        ), indent=2) + "\n")


def relay(argv):
    rate, host, command, *args = argv
    if host != "checkpoint-link" or command != "rsync" or "--server" not in args or "--sender" not in args:
        raise ValueError("expected a local rsync sender")
    bytes_per_second = int(rate) * 1024
    if bytes_per_second <= 0:
        raise ValueError("expected a positive relay rate")
    with subprocess.Popen([command, *args], stdin=sys.stdin.buffer, stdout=subprocess.PIPE) as sender:
        start = time.monotonic()
        total = 0
        for chunk in iter(lambda: sender.stdout.read1(16 * 1024), b""):
            total += len(chunk)
            delay = start + total / bytes_per_second - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            remaining = memoryview(chunk)
            with selectors.DefaultSelector() as writable:
                writable.register(sys.stdout.fileno(), selectors.EVENT_WRITE)
                while remaining:
                    if not writable.select(20):
                        raise TimeoutError("rsync relay stalled")
                    try:
                        remaining = remaining[os.write(sys.stdout.fileno(), remaining):]
                    except BlockingIOError:
                        continue
        return sender.wait(timeout=30)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--rsync-relay"]:
        sys.exit(relay(sys.argv[2:]))
    main()
