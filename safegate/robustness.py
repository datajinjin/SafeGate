"""Robustness: how much recall each detector keeps when attacks are rewritten to evade it (safegate.perturb),
and how much of it the input normalizer gives back. Benign texts get the same rewrites, so a detector that
blocks anything odd-looking shows up as a higher false-positive rate.

    python -m safegate.robustness --baselines --checkpoint models/lora-small-greet31-s13 ... --guard --llm gpt-5.4-mini
    python -m safegate.robustness --table

Each detector keeps the fpr@5% threshold chosen on clean validation text (eval/results/<name>.json): the
gateway does not know a text was rewritten. Uses the validation split; the sealed test split is not touched.
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from safegate import data
from safegate.evaluate import RESULTS_DIR, _family
from safegate.perturb import PERTURBATIONS, normalize

OUT_DIR = Path("eval/robustness")
VARIANTS = ["clean", *PERTURBATIONS]


def variant_texts(texts: list[str], variant: str, normalized: bool) -> list[str]:
    out = texts if variant == "clean" else [PERTURBATIONS[variant](t) for t in texts]
    return [normalize(t) for t in out] if normalized else out


def run(name: str, detector, rows: list[dict], threshold: float) -> dict:
    """Recall on attacks and FPR on benign rows, for every rewrite, without and with the normalizer."""
    texts = [r["text"] for r in rows]
    labels = [r["label"] for r in rows]
    # Score each distinct text once (normalized variants often equal the clean text).
    wanted = {(v, n): variant_texts(texts, v, n) for v in VARIANTS for n in (False, True)}
    unique = sorted({t for ts in wanted.values() for t in ts})
    score_of = dict(zip(unique, detector.score(unique), strict=True))
    result = {"detector": name, "threshold": threshold, "n_attack": sum(labels), "n_benign": len(labels) - sum(labels),
              "raw": {}, "normalized": {}}
    for (variant, normalized), ts in wanted.items():
        blocked = [score_of[t] >= threshold for t in ts]
        att = [b for b, y in zip(blocked, labels, strict=True) if y == 1]
        ben = [b for b, y in zip(blocked, labels, strict=True) if y == 0]
        result["normalized" if normalized else "raw"][variant] = {"recall": sum(att) / len(att),
                                                                   "fpr": sum(ben) / len(ben)}
    return result


def saved_threshold(name: str) -> float:
    return json.loads((RESULTS_DIR / f"{name}.json").read_text())["thresholds"]["fpr@5%"]


def save(result: dict, out_dir: Path = OUT_DIR) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{result['detector']}.json"
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return path


def table(results: list[dict], mode: str = "raw", metric: str = "recall") -> str:
    """Detectors that differ only by seed are averaged."""
    groups: dict[str, list[dict]] = {}
    for r in results:
        groups.setdefault(_family(r["detector"]), []).append(r)
    head = "| 탐지기 | " + " | ".join(VARIANTS) + " |"
    lines = [head, "|---|" + "---:|" * len(VARIANTS)]
    for name, rs in groups.items():
        cells = [f"{statistics.mean(r[mode][v][metric] for r in rs):.1%}" for v in VARIANTS]
        lines.append(f"| {name} ({len(rs)}) | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description="SafeGate robustness to evasion rewrites")
    p.add_argument("--baselines", action="store_true", help="rules and TF-IDF (TF-IDF is refit on train)")
    p.add_argument("--checkpoint", type=Path, action="append", default=[])
    p.add_argument("--guard", action="store_true")
    p.add_argument("--llm", metavar="MODEL", help="LLM judge, first repeat only (its cache key)")
    p.add_argument("--table", action="store_true")
    a = p.parse_args()
    val = data.load_split("val")

    def go(name, detector):
        result = run(name, detector, val, saved_threshold(name))
        print(f"{name}: jamo recall {result['raw']['jamo']['recall']:.1%} -> {save(result)}")

    if a.baselines:
        from safegate.baselines import RuleDetector, TfidfDetector

        train = data.load_split("train")
        go("rules", RuleDetector())
        go("tfidf", TfidfDetector().fit([r["text"] for r in train], [r["label"] for r in train]))
    for ckpt in a.checkpoint:
        from safegate.train import TransformerDetector

        d = TransformerDetector(ckpt)
        go(d.name, d)
    if a.guard:
        from safegate.judges import GuardDetector

        go(GuardDetector.name, GuardDetector())
    if a.llm:
        from safegate.judges import LLMJudgeDetector

        judge = LLMJudgeDetector(a.llm, repeat=1)
        go(judge.name, judge)
    if a.table or not (a.baselines or a.checkpoint or a.guard or a.llm):
        results = [json.loads(f.read_text()) for f in sorted(OUT_DIR.glob("*.json"))]
        views = [("raw", "recall", "공격 재현율"), ("normalized", "recall", "공격 재현율, 정규화 후"),
                 ("raw", "fpr", "정상 오탐률"), ("normalized", "fpr", "정상 오탐률, 정규화 후")]
        for mode, metric, title in views:
            print(f"\n{title}\n")
            print(table(results, mode, metric))


if __name__ == "__main__":
    main()
