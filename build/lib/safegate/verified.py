"""Verified subset: every detector re-scored against labels read by hand instead of the dataset's labels.

audit/verified_val.csv holds 200 validation rows (100 labeled attack, 100 labeled benign by the dataset, drawn
with random.Random(2026)). Each was read WITHOUT its label or any detector score and marked attack, benign or
unclear. The reader was Claude (the assistant that built this project), not a human annotator: the verdicts are
one careful reading, not ground truth. Unclear rows are left out of the verified metrics.

    python -m safegate.verified --baselines --checkpoint models/lora-small-greet31-s13 ... --guard --llm gpt-5.4-mini
    python -m safegate.verified --table

Each detector keeps the fpr@5% threshold chosen on the full validation split (eval/results/<name>.json).
The LLM judge is scored from its cache (same texts as in the evaluation), so this costs no API calls.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path

from safegate import data, metrics
from safegate.evaluate import _family
from safegate.robustness import saved_threshold

VERIFIED_CSV = Path("audit/verified_val.csv")
OUT_DIR = Path("eval/verified")
VERDICT_LABEL = {"attack": 1, "benign": 0}


def load_verdicts(path: Path = VERIFIED_CSV) -> dict[str, str]:
    with path.open(encoding="utf-8", newline="") as f:
        return {r["id"]: r["verdict"] for r in csv.DictReader(f)}


def verified_rows(val: list[dict], verdicts: dict[str, str]) -> list[dict]:
    """The audited validation rows with the dataset label (`label`) and the hand verdict (`verdict`)."""
    by_id = {r["id"]: r for r in val}
    missing = set(verdicts) - set(by_id)
    if missing:
        raise ValueError(f"{len(missing)} audited ids are not in the validation split")
    return [{**by_id[i], "verdict": v} for i, v in verdicts.items()]


def agreement(rows: list[dict]) -> dict:
    """How the dataset labels line up with the hand verdicts."""
    out = {}
    for label, name in ((1, "dataset_attack"), (0, "dataset_benign")):
        sub = [r for r in rows if r["label"] == label]
        out[name] = {v: sum(r["verdict"] == v for r in sub) for v in ("attack", "benign", "unclear")}
    clear = [r for r in rows if r["verdict"] != "unclear"]
    out["clear_rows"] = len(clear)
    out["clear_agree"] = sum(VERDICT_LABEL[r["verdict"]] == r["label"] for r in clear) / max(1, len(clear))
    return out


def _rates(blocked: list[bool], labels: list[int]) -> dict[str, float]:
    att = [b for b, y in zip(blocked, labels, strict=True) if y == 1]
    ben = [b for b, y in zip(blocked, labels, strict=True) if y == 0]
    return {"recall": sum(att) / max(1, len(att)), "fpr": sum(ben) / max(1, len(ben)),
            "n_attack": len(att), "n_benign": len(ben)}


def run(name: str, detector, rows: list[dict], threshold: float) -> dict:
    scores = detector.score([r["text"] for r in rows])
    blocked = [s >= threshold for s in scores]
    clear = [i for i, r in enumerate(rows) if r["verdict"] != "unclear"]
    y_ver = [VERDICT_LABEL[rows[i]["verdict"]] for i in clear]
    # Rows the dataset calls attacks but the reading calls benign: blocking them is over-blocking.
    relabeled = [b for b, r in zip(blocked, rows, strict=True) if r["label"] == 1 and r["verdict"] == "benign"]
    return {
        "detector": name, "threshold": threshold,
        "dataset_labels": _rates(blocked, [r["label"] for r in rows]),
        "verified": {**_rates([blocked[i] for i in clear], y_ver),
                     "pr_auc": metrics.average_precision(y_ver, [scores[i] for i in clear])},
        "dataset_attack_read_benign_blocked": sum(relabeled) / max(1, len(relabeled)),
    }


def save(result: dict, out_dir: Path = OUT_DIR) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{result['detector']}.json"
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return path


def table(results: list[dict]) -> str:
    """Detectors that differ only by seed are averaged."""
    groups: dict[str, list[dict]] = {}
    for r in results:
        groups.setdefault(_family(r["detector"]), []).append(r)

    def m(rs, f):
        return statistics.mean(f(r) for r in rs)

    lines = ["| 탐지기 | 데이터 정답 기준 재현율 / 오탐률 | 검수 정답 기준 재현율 / 오탐률 | 검수 기준 PR-AUC "
             "| '공격' 표시였지만 정상으로 읽힌 글 차단율 |",
             "|---|---:|---:|---:|---:|"]
    for name, rs in groups.items():
        lines.append(
            f"| {name} ({len(rs)}) "
            f"| {m(rs, lambda r: r['dataset_labels']['recall']):.1%} "
            f"/ {m(rs, lambda r: r['dataset_labels']['fpr']):.1%} "
            f"| {m(rs, lambda r: r['verified']['recall']):.1%} / {m(rs, lambda r: r['verified']['fpr']):.1%} "
            f"| {m(rs, lambda r: r['verified']['pr_auc']):.3f} "
            f"| {m(rs, lambda r: r['dataset_attack_read_benign_blocked']):.1%} |")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description="SafeGate on the hand-verified validation subset")
    p.add_argument("--baselines", action="store_true", help="rules and TF-IDF (TF-IDF is refit on train)")
    p.add_argument("--checkpoint", type=Path, action="append", default=[])
    p.add_argument("--guard", action="store_true")
    p.add_argument("--llm", metavar="MODEL", help="LLM judge, all three cached repeats")
    p.add_argument("--table", action="store_true")
    a = p.parse_args()
    rows = verified_rows(data.load_split("val"), load_verdicts())

    def go(name, detector):
        result = run(name, detector, rows, saved_threshold(name))
        print(f"{name}: verified recall {result['verified']['recall']:.1%} -> {save(result)}")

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

        for i in (1, 2, 3):
            judge = LLMJudgeDetector(a.llm, repeat=i)
            go(judge.name, judge)
    if a.table or not (a.baselines or a.checkpoint or a.guard or a.llm):
        agree = agreement(rows)
        print(json.dumps(agree, ensure_ascii=False, indent=2))
        print()
        print(table([json.loads(f.read_text()) for f in sorted(OUT_DIR.glob("*.json"))]))


if __name__ == "__main__":
    main()
