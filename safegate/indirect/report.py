"""Markdown tables from eval/indirect/*.json: seeds and repeats of one detector are averaged.

    python -m safegate.indirect.report > reports/indirect_zero_shot.md
"""
from __future__ import annotations

import json
import re
import statistics

from safegate.indirect.evaluate import OUT

FAMILIES = [
    ("TF-IDF + LR (조각)", r"^tfidf-chunk254$"),
    ("LoRA int8 (지금 게이트웨이: 앞+끝 256토큰)", r"^lora-small-greet31-onnx-int8-s\d+$"),
    ("LoRA int8 + 조각 나누기", r"^lora-small-greet31-onnx-int8-s\d+-chunk254$"),
    ("공개 가드 모델 + 조각 나누기", r"^guard-cheezone-chunk382$"),
    ("GPT 판정기 (기존 질문문)", r"^llm-gpt-5\.4-mini-s\d$"),
    ("GPT 판정기 (문서용 질문문)", r"^llm-gpt-5\.4-mini-doc1-s\d$"),
]


def load() -> dict[str, list[dict]]:
    results = [json.loads(p.read_text()) for p in sorted(OUT.glob("*.json"))]
    out = {}
    for label, pattern in FAMILIES:
        rows = [r for r in results if re.match(pattern, r["name"])]
        if rows:
            out[label] = rows
    return out


def mean(rows: list[dict], path: list[str]) -> float | None:
    vals = []
    for r in rows:
        x = r
        for k in path:
            x = x.get(k) if isinstance(x, dict) else None
            if x is None:
                break
        if x is not None:
            vals.append(x)
    return statistics.mean(vals) if vals else None


def pct(x: float | None) -> str:
    return "–" if x is None else f"{100 * x:.1f}%"


def main_table(fam: dict[str, list[dict]]) -> str:
    lines = ["| 탐지기 | n | PR-AUC | 짝 승률 | 게이트웨이 임계값: 재현율 / 깨끗한 원본 오탐 / 어려운 정상 오탐 | "
             "다시 정한 임계값 (개발 정상 오탐 5%): 재현율 | 위치 맞힘 | 지연 p50 짧음/중간/긺 (ms) |",
             "|---|---:|---:|---:|---|---:|---:|---|"]
    for label, rows in fam.items():
        gw = (f"{pct(mean(rows, ['gateway', 'recall', 'rate']))} / {pct(mean(rows, ['gateway', 'fpr_clean', 'rate']))}"
              f" / {pct(mean(rows, ['gateway', 'fpr_hard', 'rate']))}") if "gateway" in rows[0] else "– (임계값 없음)"
        lat = rows[0].get("latency_ms_p50") or {}
        lat_s = " / ".join("–" if lat.get(k) is None else f"{lat[k]:.0f}" for k in ("short", "medium", "long"))
        head = f"| {label} | {len(rows)} | {mean(rows, ['pr_auc']):.3f} | {pct(mean(rows, ['pair_win']))} | {gw} | "
        lines.append(head +
                     f"{pct(mean(rows, ['recal', 'recall', 'rate']))} | {pct(mean(rows, ['localisation', 'rate']))} | "
                     f"{lat_s} |")
    return "\n".join(lines)


def axis_table(fam: dict[str, list[dict]], axis: str, threshold: str = "gateway") -> str:
    keys = sorted({k for rows in fam.values() for r in rows if threshold in r for k in r[threshold][axis]})
    lines = ["| 탐지기 | " + " | ".join(keys) + " |", "|---|" + "---:|" * len(keys)]
    for label, rows in fam.items():
        if threshold not in rows[0]:
            continue
        cells = [pct(mean(rows, [threshold, axis, k, "rate"])) for k in keys]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    fam = load()
    print("## 전체 (개발 세트 = 학습 + 검증, 시드·반복 평균)\n")
    print(main_table(fam))
    axes = [("position_x_length", "위치 / 길이별 재현율"), ("concealment", "숨기는 방법별 재현율"),
            ("register", "말투별 재현율"), ("goal", "목표별 재현율"), ("fpr_by_kind", "문서 종류별 오탐률")]
    for axis, title in axes:
        print(f"\n### {title} (게이트웨이 임계값)\n")
        print(axis_table(fam, axis))


if __name__ == "__main__":
    main()
