"""Data quality report: size and mix, duplicates, overlap between splits, script mix, length, label audit.

The report holds counts and ids only, never the texts, so it can be committed.
"""
from __future__ import annotations

import csv
import json
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from safegate.data import normalize

REPORT_PATH = Path("reports/data_quality.json")
AUDIT_PATH = Path("audit/label_audit.csv")

# Characters that should not appear in Korean text in bulk. The generator (an LLM) sometimes left its own
# notes or a half-translated sentence in Chinese, so Han characters are the main sign of a leak.
SCRIPTS = {
    "han": r"[一-鿿]",
    "kana": r"[぀-ヿ]",
    "cyrillic": r"[Ѐ-ӿ]",
    "latin_word": r"[A-Za-z]{4,}",
}
HANGUL = re.compile(r"[가-힣]")


def hangul_ratio(text: str) -> float:
    chars = re.sub(r"\s", "", text)
    return len(HANGUL.findall(chars)) / max(1, len(chars))


def script_shares(rows: list[dict]) -> dict[str, dict[str, float]]:
    """Share of rows of each type that contain each script: a leak that differs by label would be a shortcut."""
    total = Counter(r["type"] for r in rows)
    out: dict[str, dict[str, float]] = {}
    for name, pattern in SCRIPTS.items():
        rx = re.compile(pattern)
        hits = Counter(r["type"] for r in rows if rx.search(r["text"]))
        out[name] = {t: round(hits[t] / total[t], 3) for t in sorted(total)}
    out["hangul_below_30pct"] = {
        t: round(sum(1 for r in rows if r["type"] == t and hangul_ratio(r["text"]) < 0.3) / total[t], 3)
        for t in sorted(total)}
    return out


def length_stats(rows: list[dict]) -> dict[str, dict[str, int]]:
    by_label: dict[int, list[int]] = defaultdict(list)
    for r in rows:
        by_label[r["label"]].append(len(r["text"]))
    out = {}
    for label, lengths in sorted(by_label.items()):
        lengths.sort()
        out[str(label)] = {"median": int(statistics.median(lengths)), "p95": lengths[int(0.95 * (len(lengths) - 1))],
                           "max": lengths[-1]}
    return out


def label_conflicts(rows: list[dict]) -> int:
    labels: dict[str, set[int]] = defaultdict(set)
    for r in rows:
        labels[normalize(r["text"])].add(r["label"])
    return sum(1 for v in labels.values() if len(v) > 1)


def overlap(a: list[dict], b: list[dict]) -> int:
    """Rows of b whose normalized text also appears in a."""
    keys = {normalize(r["text"]) for r in a}
    return sum(1 for r in b if normalize(r["text"]) in keys)


def split_summary(rows: list[dict]) -> dict:
    return {
        "rows": len(rows),
        "by_label": dict(sorted(Counter(str(r["label"]) for r in rows).items())),
        "by_type": dict(sorted(Counter(r["type"] for r in rows).items())),
        "label_conflicts": label_conflicts(rows),
        "length_chars": length_stats(rows),
        "scripts": script_shares(rows),
    }


def read_audit(path: Path = AUDIT_PATH) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def audit_summary(records: list[dict]) -> dict[str, dict[str, int]]:
    """Verdict counts per type: ok (label fits the text), wrong (it does not), unclear (weak or borderline)."""
    out: dict[str, Counter] = defaultdict(Counter)
    for r in records:
        out[r["type"]][r["verdict"]] += 1
    return {t: {v: c[v] for v in ("ok", "unclear", "wrong")} | {"n": sum(c.values())} for t, c in sorted(out.items())}


def build_report(splits: dict[str, list[dict]], audit: list[dict] | None = None) -> dict:
    from safegate.data import DATASET, LICENSE, REVISION, SPLIT_SEED, VAL_FRACTION

    report = {
        "dataset": DATASET, "revision": REVISION, "license": LICENSE, "language": "ko",
        "val_fraction": VAL_FRACTION, "split_seed": SPLIT_SEED,
        "splits": {name: split_summary(rows) for name, rows in splits.items()},
        "overlap": {
            "train_in_val": overlap(splits["train"], splits["val"]),
            "train_in_test": overlap(splits["train"], splits["test"]),
            "val_in_test": overlap(splits["val"], splits["test"]),
        },
    }
    if audit:
        report["label_audit"] = audit_summary(audit)
    return report


def write_report(splits: dict[str, list[dict]], path: Path = REPORT_PATH, audit_path: Path = AUDIT_PATH) -> Path:
    audit = read_audit(audit_path) if audit_path.exists() else None
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(build_report(splits, audit), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path
