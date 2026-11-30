"""Compare teacher-forced decode on a fixed prefix of one SWE replay."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np


def frames(messages, calls):
    pending, data = [], bytearray()
    rounds = 0
    for msg in messages:
        role = msg["role"]
        content = (msg.get("content") or "").strip()
        if role != "assistant":
            pending.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
            continue
        for tool in msg.get("tool_calls") or []:
            content += "\n<tool_call>\n" + json.dumps(tool["function"], ensure_ascii=False) + "\n</tool_call>"
        body = ("".join(pending) + "<|im_start|>assistant\n").encode()
        reply = (content + "<|im_end|>\n").encode()
        data.extend(f"{len(body)} {len(reply)}\n".encode() + body + reply)
        pending.clear()
        rounds += 1
        if rounds == calls:
            return data
    raise ValueError("trajectory has fewer turns than requested")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("worker", "model", "trajectory", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--calls", type=int, default=2)
    parser.add_argument("--context", type=int, default=4096)
    parser.add_argument("--mib", type=int, default=448)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if min(args.calls, args.context, args.mib, args.repeats) <= 0:
        parser.error("calls, context, mib and repeats must be positive")
    raw = args.trajectory.read_bytes()
    trajectory = json.loads(raw)
    payload = frames(trajectory["messages"], args.calls)
    result = dict(instance=trajectory["instance_id"], sha256=hashlib.sha256(raw).hexdigest(),
                  model=args.model.name, block=64, budget=2048, capacity_mib=args.mib,
                  context=args.context, timing=[])
    with tempfile.TemporaryDirectory() as tmp:
        def run(mode, verify):
            env = dict(os.environ, KV_MODE=mode, KV_MIB=str(args.mib))
            env.pop("KV_LOGITS", None)
            path = Path(tmp) / mode
            if verify:
                env["KV_LOGITS"] = str(path)
            proc = subprocess.run([args.worker, args.model, os.devnull, "64", "2048", str(args.context)],
                                  input=payload, capture_output=True, env=env)
            lines = proc.stdout.decode().splitlines()
            if proc.returncode or len(lines) != args.calls or any(not s.startswith("ok ") for s in lines):
                raise RuntimeError(f"{mode}: {lines} {proc.stderr.decode()[-4000:]}")
            metrics = []
            inputs = {}
            for line in proc.stderr.decode().splitlines():
                if line.startswith("KV_INPUT_SECONDS "):
                    _, call, elapsed = line.split()
                    inputs[int(call)] = float(elapsed)
                if line.startswith("KV_METRIC "):
                    _, call, n, seconds, boundary, demand, speculative, wait = line.split()
                    metrics.append(dict(call=int(call), tokens=int(n), seconds=float(seconds),
                                        boundary_seconds=float(boundary), input_to_first_logits_seconds=inputs[int(call)], cumulative_demand_bytes=int(demand),
                                        cumulative_prefetch_bytes=int(speculative), cumulative_wait_seconds=float(wait)))
            if len(metrics) != args.calls:
                raise RuntimeError("missing timing data")
            return metrics
        result["validation"] = {}
        for mode in ("reference", "demand", "prefetch"):
            run(mode, True)
            if mode == "reference":
                continue
            ref = np.memmap(Path(tmp)/"reference", dtype=np.float32, mode="r")
            data = np.memmap(Path(tmp)/mode, dtype=np.float32, mode="r")
            if ref.shape != data.shape or not len(ref):
                raise ValueError(f"{mode} logits length mismatch")
            if not np.isfinite(ref).all() or not np.allclose(ref, data, atol=1e-4, rtol=1e-4):
                raise ValueError(f"{mode} logits mismatch, max error {np.max(np.abs(ref-data))}")
            result["validation"][mode] = dict(values=len(ref), max_abs=float(np.max(np.abs(ref-data))))
        for repeat in range(args.repeats):
            for mode in (("demand","prefetch") if repeat % 2 == 0 else ("prefetch","demand")):
                stats = run(mode, False)
                result["timing"].append(dict(repeat=repeat+1, mode=mode, rounds=stats,
                    tokens_per_second=sum(s["tokens"] for s in stats)/sum(s["seconds"] for s in stats)))
                args.output.write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    main()
