"""End-to-end check of the running gateway: a real uvicorn server, the real model, real HTTP calls.

    python -m safegate.gateway_bench --checkpoint models/lora-small-greet31-s13        # -> eval/gateway/bench.json
    python -m safegate.gateway_bench --onnx models/lora-small-greet31-s13/onnx/int8.onnx  # -> bench-onnx-int8.json

1. Sends every validation text once, one at a time, and compares the gateway's block decisions with the offline
   evaluation (eval/results/<model>.json, same fpr@5% threshold). They should match closely; the gateway scores the
   normalized text, which differs from the raw text only for a few rows.
2. Latency: client-side round trip (HTTP + JSON + pipeline) and the server's own per-stage timings.
3. Throughput with 1 and 4 concurrent clients on this machine (CPU, 4 cores).
Repeated 3 times (whole runs); writes eval/gateway/bench.json.
Uses the validation split; the sealed test split is not touched.
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

from safegate import data

OUT = Path("eval/gateway/bench.json")


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _pct(values: list[float], q: float) -> float:
    v = sorted(values)
    return round(v[int(q * (len(v) - 1))], 2)


def start_server(model: Path, port: int, log_path: Path) -> subprocess.Popen:
    """model: a checkpoint directory (PyTorch) or an exported .onnx file (onnxruntime)."""
    onnx = model.suffix == ".onnx"
    env = {**os.environ, "SAFEGATE_LOG": str(log_path),
           "SAFEGATE_ONNX": str(model) if onnx else "",  # empty: the PyTorch checkpoint below
           "SAFEGATE_CHECKPOINT": "" if onnx else str(model)}
    proc = subprocess.Popen([sys.executable, "-m", "uvicorn", "safegate.gateway:app", "--port", str(port),
                             "--log-level", "warning"], env=env)
    for _ in range(600):
        try:
            if httpx.get(f"http://127.0.0.1:{port}/healthz", timeout=1).status_code == 200:
                return proc
        except httpx.HTTPError:
            pass
        if proc.poll() is not None:
            raise RuntimeError("gateway exited during startup")
        time.sleep(0.5)
    proc.terminate()
    raise RuntimeError("gateway did not start")


def run(checkpoint: Path, concurrency: tuple[int, ...] = (1, 4), throughput_n: int = 200) -> dict:
    val = data.load_split("val")
    port = _free_port()
    log_path = Path("runs/gateway_bench.jsonl")
    log_path.unlink(missing_ok=True)
    proc = start_server(checkpoint, port, log_path)
    url = f"http://127.0.0.1:{port}/v1/check"
    try:
        with httpx.Client(timeout=60) as client:
            health = client.get(f"http://127.0.0.1:{port}/healthz").json()
            client.post(url, json={"text": "준비 운동"})  # warm-up
            rtt, bodies = [], []
            for r in val:
                t = time.perf_counter()
                resp = client.post(url, json={"text": r["text"]})
                rtt.append((time.perf_counter() - t) * 1000)
                resp.raise_for_status()
                bodies.append(resp.json())

        blocked = [b["decision"] == "block" for b in bodies]
        att = [b for b, r in zip(blocked, val, strict=True) if r["label"] == 1]
        ben = [b for b, r in zip(blocked, val, strict=True) if r["label"] == 0]
        offline = json.loads((Path("eval/results") / f"{health['model']}.json").read_text())["val"]["at"]["fpr@5%"]
        stages = {k: {"p50": _pct([b["timings_ms"][k] for b in bodies], 0.5),
                      "p95": _pct([b["timings_ms"][k] for b in bodies], 0.95)}
                  for k in ("normalize", "classify", "pii", "total")}

        def one(text: str) -> float:
            with httpx.Client(timeout=120) as c:
                t = time.perf_counter()
                c.post(url, json={"text": text}).raise_for_status()
                return (time.perf_counter() - t) * 1000

        texts = [r["text"] for r in val[:throughput_n]]
        throughput = {}
        for workers in concurrency:
            t = time.perf_counter()
            with ThreadPoolExecutor(workers) as pool:
                lat = list(pool.map(one, texts))
            wall = time.perf_counter() - t
            throughput[str(workers)] = {"requests_per_s": round(len(texts) / wall, 1), "p50_ms": _pct(lat, 0.5),
                                        "p95_ms": _pct(lat, 0.95)}
        log_lines = log_path.read_text(encoding="utf-8").splitlines()
    finally:
        proc.terminate()
        proc.wait(timeout=30)

    return {
        "model": health["model"], "threshold": health["threshold"], "n": len(val),
        "gateway": {"recall": sum(att) / len(att), "fpr": sum(ben) / len(ben)},
        "offline": {"recall": offline["recall"], "fpr": offline["fpr"]},
        "normalized_share": sum(b["normalized"] for b in bodies) / len(bodies),
        "pii_texts": sum(bool(b["pii"]) for b in bodies),
        "client_rtt_ms": {"p50": _pct(rtt, 0.5), "p95": _pct(rtt, 0.95)},
        "server_stages_ms": stages, "throughput": throughput,
        "log_lines": len(log_lines),
        "log_has_text": any(r["text"][:40] in line for r in val[:100] for line in log_lines if len(r["text"]) >= 40),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="End-to-end gateway benchmark")
    p.add_argument("--checkpoint", type=Path, default=Path("models/lora-small-greet31-s13"))
    p.add_argument("--onnx", type=Path, help="serve this exported model instead of the checkpoint")
    p.add_argument("--repeats", type=int, default=3, help="whole runs; latency varies between runs on a shared CPU")
    a = p.parse_args()
    result = {"repeats": a.repeats, "runs": []}
    for _ in range(a.repeats):
        result["runs"].append(run(a.onnx or a.checkpoint))
        print(json.dumps(result["runs"][-1]))
    out = OUT.with_name(f"bench-onnx-{a.onnx.stem}.json") if a.onnx else OUT
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
