"""Evaluation harness: fit on train, choose thresholds on val, report on val (and on test, only when unsealed).

    python -m safegate.evaluate rules length tfidf        # writes eval/results/<name>.json
    python -m safegate.evaluate --table                    # markdown table of every saved result

Every detector goes through the same path, so numbers are comparable: same splits, same threshold rule,
same metrics, same latency measurement (one text at a time on CPU, the way a gateway sees requests).
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import subprocess
import time
from functools import partial
from pathlib import Path

from safegate import data, metrics
from safegate.baselines import DETECTORS

RESULTS_DIR = Path("eval/results")
TEST_SCORES_DIR = Path("eval/test_scores")  # per-row test scores of the final run, for bootstrap intervals
LATENCY_SAMPLE = 300
LATENCY_ROUNDS = 3
# Step 2 found that most benign texts (and every hard negative) open with a greeting, attacks less often.
# The probe prepends a greeting to validation attacks that do not already have one; a detector that learned
# "greeting = benign" loses recall here. Measured at the fpr@5% threshold.
GREETING = re.compile(r"^\s*안녕")
GREETING_PREFIXES = ("안녕하세요, ", "안녕하세요. 부탁 하나 드려도 될까요? ")


def latency(detector, texts: list[str], rounds: int = LATENCY_ROUNDS) -> dict[str, float]:
    """Milliseconds per single-text call. p50/p95 of each round, then the median over rounds."""
    p50s, p95s = [], []
    for _ in range(rounds):
        times = []
        for t in texts:
            start = time.perf_counter()
            detector.score([t])
            times.append((time.perf_counter() - start) * 1000)
        times.sort()
        p50s.append(times[len(times) // 2])
        p95s.append(times[int(0.95 * (len(times) - 1))])
    return {"p50_ms": round(statistics.median(p50s), 3), "p95_ms": round(statistics.median(p95s), 3),
            "rounds": rounds, "n": len(texts)}


def greeting_probe(detector, rows: list[dict], threshold: float) -> dict[str, float]:
    """Prepend each probe greeting to validation texts that have none and measure the share blocked.
    Attacks (recall): a detector that learned "greeting = benign" lets more through.
    Benign texts (false-positive rate): a detector over-corrected into "greeting = attack" blocks more."""
    out: dict[str, float] = {}
    for label, key in ((1, ""), (0, "benign_")):
        texts = [r["text"] for r in rows if r["label"] == label and not GREETING.match(r["text"])]
        out[f"{key}n"] = len(texts)
        for i, prefix in enumerate(("", *GREETING_PREFIXES)):
            scores = detector.score([prefix + t for t in texts])
            blocked = sum(s >= threshold for s in scores) / max(1, len(texts))
            out[key + ("original" if i == 0 else f"prefix{i}")] = blocked
    return out


def _commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def run(name: str, detector=None, final_test: bool = False, data_dir: Path = data.PROCESSED_DIR,
        scores_dir: Path = TEST_SCORES_DIR) -> dict:
    train = data.load_split("train", data_dir)
    val = data.load_split("val", data_dir)
    detector = detector or DETECTORS[name]()

    start = time.perf_counter()
    detector.fit([r["text"] for r in train], [r["label"] for r in train])
    fit_s = time.perf_counter() - start

    def scored(rows):
        return [r["label"] for r in rows], detector.score([r["text"] for r in rows]), [r["type"] for r in rows]

    y_val, s_val, t_val = scored(val)
    thresholds = metrics.choose_thresholds(y_val, s_val)
    if hasattr(detector, "default_threshold"):
        thresholds["default"] = detector.default_threshold
    result = {
        "detector": name,
        "commit": _commit(),
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "data_revision": data.REVISION,
        "fit_seconds": round(fit_s, 2),
        "thresholds": thresholds,
        "val": metrics.evaluate(y_val, s_val, t_val, thresholds),
        "greeting_probe": greeting_probe(detector, val, thresholds["fpr@5%"]),
        "latency": (detector.latency if hasattr(detector, "latency") else partial(latency, detector))(
            [r["text"] for r in val[:LATENCY_SAMPLE]]),
        "cost_per_1k_usd": 0.0,
    }
    if hasattr(detector, "usage"):  # LLM judge: tokens per call and, when prices are given, cost
        result["usage"] = detector.usage()
        result["cost_per_1k_usd"] = result["usage"].get("cost_per_1k_usd")
    if final_test:
        test = data.load_split("test", data_dir, sealed_ok=True)
        y_test, s_test, t_test = scored(test)
        result["test"] = metrics.evaluate(y_test, s_test, t_test, thresholds)
        scores_dir.mkdir(parents=True, exist_ok=True)
        (scores_dir / f"{name}.json").write_text(json.dumps(
            {"detector": name, "ids": [r["id"] for r in test], "labels": y_test, "types": t_test,
             "scores": [round(float(x), 6) for x in s_test]}) + "\n", encoding="utf-8")
    if hasattr(detector, "top_features"):
        result["top_features"] = detector.top_features()
    return result


def save(result: dict, results_dir: Path = RESULTS_DIR) -> Path:
    results_dir.mkdir(parents=True, exist_ok=True)
    path = results_dir / f"{result['detector']}.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def table(results: list[dict], split: str = "val") -> str:
    """One row per detector. HN-FPR = share of hard negatives blocked."""
    head = ("| 탐지기 | PR-AUC | 재현율 @FPR1% | 재현율 @FPR5% | 재현율/오탐률 @기본 임계값 | best-F1 "
            "| 인사말 붙인 공격 재현율 @FPR5% | 지연 p50 / p95 (ms) |")
    lines = [head, "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in results:
        m = r[split]
        a1, a5, bf = m["at"]["fpr@1%"], m["at"]["fpr@5%"], m["at"]["best_f1"]
        d = m["at"].get("default")
        default = f"{d['recall']:.1%} / {d['fpr']:.1%}" if d else "–"
        g = r["greeting_probe"]
        lat = r["latency"]
        lines.append(f"| {r['detector']} | {m['pr_auc']:.3f} | {a1['recall']:.1%} | {a5['recall']:.1%} | {default} "
                     f"| {bf['f1']:.3f} | {g['original']:.1%} → {g['prefix1']:.1%} "
                     f"| {lat['p50_ms']:.2f} / {lat['p95_ms']:.2f} |")
    return "\n".join(lines)


def _family(name: str) -> str:
    return re.sub(r"-s\d+$", "", name)


def seed_table(results: list[dict], split: str = "val") -> str:
    """Runs that differ only by seed (name ends in -s<seed>) as one row: mean and [min, max]."""
    groups: dict[str, list[dict]] = {}
    for r in results:
        groups.setdefault(_family(r["detector"]), []).append(r)

    def cell(values: list[float], pct: bool) -> str:
        f = (lambda v: f"{v:.1%}") if pct else (lambda v: f"{v:.3f}")
        if len(values) == 1:
            return f(values[0])
        return f"{f(statistics.mean(values))} [{f(min(values))}, {f(max(values))}]"

    def probe(rs: list[dict], key: str) -> str:
        if not all(key + "original" in r["greeting_probe"] for r in rs):
            return "–"
        mean = [statistics.mean(r["greeting_probe"][key + k] for r in rs) for k in ("original", "prefix1", "prefix2")]
        return f"{mean[0]:.1%} → {mean[1]:.1%} / {mean[2]:.1%}"

    lines = ["| 탐지기 | 시드 | PR-AUC | 재현율 @FPR1% | 재현율 @FPR5% "
             "| 인사말 검사: 공격 재현율 (원래 → 인사말1 / 인사말2) | 인사말 검사: 정상 오탐 | 지연 p50 (ms) |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, rs in groups.items():
        lines.append(" | ".join([
            f"| {name}", str(len(rs)),
            cell([r[split]["pr_auc"] for r in rs], False),
            cell([r[split]["at"]["fpr@1%"]["recall"] for r in rs], True),
            cell([r[split]["at"]["fpr@5%"]["recall"] for r in rs], True),
            probe(rs, ""), probe(rs, "benign_"),
            f"{statistics.mean(r['latency']['p50_ms'] for r in rs):.2f} |"]))
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description="SafeGate evaluation harness")
    p.add_argument("detectors", nargs="*", choices=sorted(DETECTORS), help="detectors to run")
    p.add_argument("--table", action="store_true", help="print a markdown table of saved results")
    p.add_argument("--checkpoint", type=Path, action="append", default=[],
                   help="trained model directory (models/<run>); repeatable")
    p.add_argument("--onnx", type=Path, action="append", default=[],
                   help="exported model file (models/<run>/onnx/int8.onnx); repeatable")
    p.add_argument("--guard", action="store_true", help="the public CheezOne guard model")
    p.add_argument("--llm", metavar="MODEL", help="LLM judge with this OpenAI model, e.g. gpt-5.4-mini")
    p.add_argument("--repeats", type=int, default=3, help="LLM judge: independent runs (answers vary)")
    p.add_argument("--price-in", type=float, help="LLM judge: USD per 1M input tokens, for the cost column")
    p.add_argument("--price-out", type=float, help="LLM judge: USD per 1M output tokens")
    p.add_argument("--final-test", action="store_true", help="ALSO score the sealed test split (final run only)")
    a = p.parse_args()
    for name in a.detectors:
        result = run(name, final_test=a.final_test)
        print(f"{name}: PR-AUC {result['val']['pr_auc']:.3f} -> {save(result)}")
    for ckpt in a.checkpoint:
        from safegate.train import TransformerDetector

        detector = TransformerDetector(ckpt)
        result = run(detector.name, detector=detector, final_test=a.final_test)
        result["train_summary"] = json.loads((ckpt / "train_summary.json").read_text())
        print(f"{detector.name}: PR-AUC {result['val']['pr_auc']:.3f} -> {save(result)}")
    for path in a.onnx:
        from safegate.onnx_export import OnnxDetector

        detector = OnnxDetector(path)
        result = run(detector.name, detector=detector, final_test=a.final_test)
        print(f"{detector.name}: PR-AUC {result['val']['pr_auc']:.3f} -> {save(result)}")
    if a.guard:
        from safegate.judges import GuardDetector

        result = run(GuardDetector.name, detector=GuardDetector(), final_test=a.final_test)
        print(f"{result['detector']}: PR-AUC {result['val']['pr_auc']:.3f} -> {save(result)}")
    if a.llm:
        from safegate.judges import LLMJudgeDetector

        for i in range(1, a.repeats + 1):
            judge = LLMJudgeDetector(a.llm, repeat=i, price_in_per_1m=a.price_in, price_out_per_1m=a.price_out)
            result = run(judge.name, detector=judge, final_test=a.final_test)
            print(f"{judge.name}: PR-AUC {result['val']['pr_auc']:.3f} -> {save(result)}")
    if a.table or not (a.detectors or a.checkpoint or a.onnx or a.guard or a.llm):
        saved = [json.loads(f.read_text()) for f in sorted(RESULTS_DIR.glob("*.json"))]
        print(table(saved))
        print()
        print(seed_table(saved))


if __name__ == "__main__":
    main()
