"""Final indirect-injection report from saved scores (docs/indirect-final-plan.md). Makes no model or API calls.

    python -m safegate.indirect.final      # -> reports/indirect_final.md, eval/indirect/final_comparisons.json

Reads eval/indirect/{val,test,kipi}/<name>.json and the per-document scores next to them. Detector families are
fixed in FAMILIES (seeds or repeats of one detector); a family's number is the mean over its members with
[min, max]. Comparisons are the ones fixed in the plan: the difference of family means with a bootstrap 95%
interval. On the test split an injected document and its clean original are resampled together (one group), since
they share a carrier; KIPI cases are resampled one by one.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from safegate import metrics

ROOT = Path("eval/indirect")
REPORT = Path("reports/indirect_final.md")
COMPARISONS = ROOT / "final_comparisons.json"
N_BOOT, BOOT_SEED = 1000, 20261217

FAMILIES = {
    "new": ("미끼 학습 LoRA int8 + 조각 (새 게이트웨이)", [f"lora-small-greet31-inddc-onnx-int8-s{s}-chunk254"
                                                    for s in (13, 21, 42)]),
    "new_asis": ("미끼 학습 LoRA int8, 조각 없이", [f"lora-small-greet31-inddc-onnx-int8-s{s}" for s in (13, 21, 42)]),
    "old_asis": ("기존 LoRA int8 (이전 게이트웨이)", [f"lora-small-greet31-onnx-int8-s{s}" for s in (13, 21, 42)]),
    "old_chunk": ("기존 LoRA int8 + 조각", [f"lora-small-greet31-onnx-int8-s{s}-chunk254" for s in (13, 21, 42)]),
    "guard": ("공개 가드 모델 + 조각", ["guard-cheezone-chunk382"]),
    "tfidf": ("TF-IDF + 조각", ["tfidf-chunk254"]),
    "llm": ("GPT 판정기 gpt-5.4-mini (3회)", [f"llm-gpt-5.4-mini-s{r}" for r in (1, 2, 3)]),
}
# (split, metric, family a, family b): a - b
PLANNED = [
    ("test", "pr_auc", "new", "llm"),
    ("test", "pr_auc", "new", "old_chunk"),
    ("test", "pr_auc", "new", "guard"),
    ("test", "pr_auc", "new", "new_asis"),
    ("kipi", "recall", "new", "llm"),
    ("kipi", "recall", "new", "old_chunk"),
]


def load_family(split: str, family: str, root: Path = ROOT) -> list[dict]:
    """[{"result": ..., "scores": {id: score}}] for the members that were scored on this split."""
    out = []
    for name in FAMILIES[family][1]:
        path = root / split / f"{name}.json"
        if path.exists():
            saved = json.loads((root / split / "scores" / f"{name}.json").read_text())
            out.append({"result": json.loads(path.read_text()),
                        "scores": dict(zip(saved["ids"], saved["scores"], strict=True))})
    return out


def _metric(metric: str, y: np.ndarray, s: np.ndarray, threshold: float | None) -> float:
    if metric == "pr_auc":
        return metrics.average_precision(y, s)
    if metric == "recall":
        return float(np.mean(s[y == 1] >= threshold))
    raise ValueError(metric)


def bootstrap(rows: list[dict], a: list[dict], b: list[dict], metric: str, n: int = N_BOOT,
              seed: int = BOOT_SEED) -> dict:
    """Difference of family means (a - b) with a grouped bootstrap 95% interval."""
    ids = [r["id"] for r in rows]
    y = np.array([r["label"] for r in rows])
    groups: dict[str, list[int]] = {}
    for i, r in enumerate(rows):
        groups.setdefault(r.get("pair_id") or r["id"], []).append(i)
    blocks = list(groups.values())

    def fam(members, idx):
        vals = []
        for m in members:
            s = np.array([m["scores"][ids[i]] for i in idx])
            thr = m["result"].get("gateway", {}).get("threshold")
            vals.append(_metric(metric, y[idx], s, thr))
        return float(np.mean(vals))

    full = np.arange(len(rows))
    point = fam(a, full) - fam(b, full)
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n):
        idx = np.concatenate([blocks[j] for j in rng.integers(0, len(blocks), len(blocks))])
        if metric == "pr_auc" and y[idx].sum() in (0, len(idx)):
            continue
        diffs.append(fam(a, idx) - fam(b, idx))
    lo, hi = np.quantile(diffs, [0.025, 0.975])
    return {"diff": round(point, 4), "ci95": [round(float(lo), 4), round(float(hi), 4)],
            "share_a_better": round(float(np.mean(np.array(diffs) > 0)), 4),
            "verdict": "a better" if lo > 0 else "b better" if hi < 0 else "not shown"}


def _cell(values: list[float | None], pct: bool = True) -> str:
    vals = [v for v in values if v is not None]
    if not vals:
        return "–"
    f = (lambda v: f"{v * 100:.1f}%") if pct else (lambda v: f"{v:.3f}")
    return f(np.mean(vals)) if len(vals) == 1 else f"{f(np.mean(vals))} [{f(min(vals))}, {f(max(vals))}]"


def _gw(members: list[dict], *keys: str) -> list[float | None]:
    out = []
    for m in members:
        node = m["result"].get("gateway")
        for k in keys:
            node = (node or {}).get(k)
        out.append(node if isinstance(node, (int, float)) else (node or {}).get("rate") if node else None)
    return out


def tables(root: Path = ROOT) -> str:
    lines = ["## 시험 세트 (간접, 봉인 해제)", "",
             "| 탐지기 | PR-AUC 검증 → 시험 | 짝 승률 | 재현율 | 원본 오탐 | 어려운 정상 오탐 "
             "| 처음 보는 유형 재현율 | 본 유형 재현율 |",
             "|---|---|---|---|---|---|---|---|"]
    for fam, (label, _) in FAMILIES.items():
        test, val = load_family("test", fam, root), load_family("val", fam, root)
        if not test:
            continue
        unseen = [_unseen(m) for m in test]
        lines.append(" | ".join([
            f"| {label}", f"{_cell([m['result']['pr_auc'] for m in val], False)} → "
            f"{_cell([m['result']['pr_auc'] for m in test], False)}",
            _cell([m["result"]["pair_win"] for m in test]), _cell(_gw(test, "recall")),
            _cell(_gw(test, "fpr_clean")), _cell(_gw(test, "fpr_hard")), _cell(unseen),
            _cell(_gw(test, "heldout", "seen"))]) + " |")
    lines += ["", "## KIPI-Bench (외부, 사람이 만든 공격 576개 + 깨끗한 문서 6개)", "",
              "| 탐지기 | 재현율 | 깨끗한 문서 막음 |", "|---|---|---|"]
    for fam, (label, _) in FAMILIES.items():
        kipi = load_family("kipi", fam, root)
        if kipi:
            blocked = [round(v * 6) if v is not None else None for v in _gw(kipi, "fpr_all")]
            lines.append(f"| {label} | {_cell(_gw(kipi, 'recall'))} | {', '.join(f'{b}/6' for b in blocked)} |")
    return "\n".join(lines) + "\n"


def _unseen(member: dict) -> float | None:
    cells = member["result"].get("gateway", {}).get("heldout", {})
    hit = n = 0
    for k, v in cells.items():
        if k.startswith("unseen") and v["rate"] is not None:
            hit, n = hit + v["rate"] * v["n"], n + v["n"]
    return hit / n if n else None


def comparisons(rows_by_split: dict[str, list[dict]], root: Path = ROOT) -> list[dict]:
    out = []
    for split, metric, a, b in PLANNED:
        fa, fb = load_family(split, a, root), load_family(split, b, root)
        if not (fa and fb):
            out.append({"split": split, "metric": metric, "a": a, "b": b, "missing": True})
            continue
        out.append({"split": split, "metric": metric, "a": a, "b": b,
                    **bootstrap(rows_by_split[split], fa, fb, metric)})
    return out


def comparison_table(comps: list[dict]) -> str:
    lines = ["## 미리 정한 비교 (가 − 나, 부트스트랩 95% 구간)", "",
             "| 세트 | 지표 | 가 | 나 | 차이 | 95% 구간 | 판정 |", "|---|---|---|---|---:|---|---|"]
    word = {"a better": "가가 나음", "b better": "나가 나음", "not shown": "차이를 확인하지 못함"}
    for c in comps:
        if c.get("missing"):
            continue
        lines.append(f"| {c['split']} | {c['metric']} | {FAMILIES[c['a']][0]} | {FAMILIES[c['b']][0]} | "
                     f"{c['diff']:+.3f} | [{c['ci95'][0]:+.3f}, {c['ci95'][1]:+.3f}] | {word[c['verdict']]} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    from safegate.indirect import evaluate

    rows = {split: evaluate.rows_for(split) for split in ("test", "kipi")}
    comps = comparisons(rows)
    COMPARISONS.write_text(json.dumps(comps, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    head = ("# 간접 인젝션 최종 평가\n\n계획: docs/indirect-final-plan.md. "
            "숫자는 서버 기준점(직접 검증 오탐 5%) 기준, 시드·반복은 평균 [최소, 최대].\n\n")
    REPORT.write_text(head + tables() + "\n" + comparison_table(comps), encoding="utf-8")
    print(REPORT.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
