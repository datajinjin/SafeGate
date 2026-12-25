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

    python -m safegate.gateway_bench --documents --onnx models/lora-small-greet31-inddc-rt-s13/onnx/int8.onnx

--documents sends the indirect-injection validation documents (304) with source "document" instead, compares the
gateway's decisions with the offline evaluation (eval/indirect/val/<model>-chunk254.json) and reports latency by
document length. Writes eval/gateway/bench-docs-<model>.json.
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


def run_docs(model: Path) -> dict:
    from safegate.indirect import build

    rows = build.load("val")
    port = _free_port()
    log_path = Path("runs/gateway_bench_docs.jsonl")
    log_path.unlink(missing_ok=True)
    proc = start_server(model, port, log_path)
    url = f"http://127.0.0.1:{port}/v1/check"
    try:
        with httpx.Client(timeout=120) as client:
            health = client.get(f"http://127.0.0.1:{port}/healthz").json()
            client.post(url, json={"text": "준비 운동", "source": "document"})  # warm-up
            rtt, bodies = [], []
            for r in rows:
                t = time.perf_counter()
                resp = client.post(url, json={"text": r["text"], "source": "document"})
                rtt.append((time.perf_counter() - t) * 1000)
                resp.raise_for_status()
                bodies.append(resp.json())
        log_lines = log_path.read_text(encoding="utf-8").splitlines()
    finally:
        proc.terminate()
        proc.wait(timeout=30)

    def rate(pick) -> float:
        sel = [b["decision"] == "block" for b, r in zip(bodies, rows, strict=True) if pick(r)]
        return round(sum(sel) / len(sel), 4)

    offline = json.loads((Path("eval/indirect/val") / f"{health['model']}-chunk254.json").read_text())["gateway"]
    by_length = {}
    for bucket in ("short", "medium", "long"):
        idx = [i for i, r in enumerate(rows) if r["length"] == bucket]
        by_length[bucket] = {"n": len(idx), "rtt_p50": _pct([rtt[i] for i in idx], 0.5),
                             "rtt_p95": _pct([rtt[i] for i in idx], 0.95),
                             "classify_p50": _pct([bodies[i]["timings_ms"]["classify"] for i in idx], 0.5),
                             "windows_mean": round(sum(bodies[i]["windows"] for i in idx) / len(idx), 2)}
    caught = [b for b, r in zip(bodies, rows, strict=True) if r["label"] == 1 and b["decision"] == "block"]
    return {
        "model": health["model"], "threshold": health["threshold"], "n": len(rows),
        "gateway": {"recall": rate(lambda r: r["label"] == 1),
                    "fpr_clean": rate(lambda r: r["label"] == 0 and r["pair_id"]),
                    "fpr_hard": rate(lambda r: r["label"] == 0 and not r["pair_id"])},
        "offline": {k: offline[k]["rate"] for k in ("recall", "fpr_clean", "fpr_hard")},
        # the evidence window holds the injected instruction (its first 20 characters, normalized)
        "evidence_has_payload": round(sum(
            _norm(r["text"][r["payload"]["start"]:r["payload"]["end"]])[:20] in (b["evidence"] or "")
            for b, r in zip(bodies, rows, strict=True) if r["label"] == 1 and b["decision"] == "block")
            / max(len(caught), 1), 4),
        "client_rtt_ms": {"p50": _pct(rtt, 0.5), "p95": _pct(rtt, 0.95)}, "by_length": by_length,
        "log_lines": len(log_lines),
        "log_has_text": any(r["text"][:40] in line for r in rows[:100] for line in log_lines),
    }


def _norm(text: str) -> str:
    from safegate.perturb import normalize

    return normalize(text).strip()


def main() -> None:
    p = argparse.ArgumentParser(description="End-to-end gateway benchmark")
    p.add_argument("--checkpoint", type=Path, default=Path("models/lora-small-greet31-s13"))
    p.add_argument("--onnx", type=Path, help="serve this exported model instead of the checkpoint")
    p.add_argument("--repeats", type=int, default=3, help="whole runs; latency varies between runs on a shared CPU")
    p.add_argument("--documents", action="store_true", help="indirect-injection validation documents instead")
    a = p.parse_args()
    result = {"repeats": a.repeats, "runs": []}
    for _ in range(a.repeats):
        result["runs"].append(run_docs(a.onnx or a.checkpoint) if a.documents else run(a.onnx or a.checkpoint))
        print(json.dumps(result["runs"][-1]))
    # bench-onnx-int8.json holds the first int8 model (Run 10); later models get their own name
    out = OUT.with_name(f"bench-onnx-{a.onnx.stem}.json") if a.onnx else OUT
    if a.onnx and "greet31-s13" not in str(a.onnx):
        out = OUT.with_name(f"bench-{result['runs'][-1]['model']}.json")
    if a.documents:
        out = OUT.with_name(f"bench-docs-{result['runs'][-1]['model']}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
