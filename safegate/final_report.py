"""Final report on the sealed test split (step 10). Reads what `python -m safegate.evaluate --final-test ...` wrote.

    python -m safegate.final_report            # tables + bootstrap intervals -> eval/final/report.json

What is reported was fixed before the test split was opened (docs/final-eval-plan.md):
- per detector family (seeds averaged, [min, max]): PR-AUC on validation and test; recall and FPR on test at the
  fpr@5% threshold chosen on validation (does the operating point survive a new distribution?)
- the share blocked per test type
- bootstrap 95% intervals (1,000 resamples of test rows) for the PR-AUC difference of the pre-registered pairs.
  For a family with several seeds, each resample averages the seeds' PR-AUC.
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path

import numpy as np

from safegate import metrics
from safegate.evaluate import RESULTS_DIR, TEST_SCORES_DIR, _family

OUT = Path("eval/final/report.json")
N_BOOT = 1000
BOOT_SEED = 2026
# (a, b): is a better than b on test PR-AUC? Fixed in docs/final-eval-plan.md before the test split was opened.
PAIRS = [
    ("lora-small-greet31", "tfidf"),
    ("lora-small-greet31", "llm-gpt-5.4-mini"),
    ("lora-small-greet31", "guard-cheezone"),
    ("lora-small-greet31", "lora-small"),
    ("full-small-greet31", "lora-small-greet31"),
    ("lora-small-greet31-onnx-int8", "lora-small-greet31"),
]


def load(results_dir: Path = RESULTS_DIR, scores_dir: Path = TEST_SCORES_DIR):
    results = [json.loads(f.read_text()) for f in sorted(results_dir.glob("*.json"))]
    results = [r for r in results if "test" in r]
    loaded = [json.loads(f.read_text()) for f in sorted(scores_dir.glob("*.json"))]
    scores = {s["detector"]: s for s in loaded}
    return results, scores


def families(results: list[dict]) -> dict[str, list[dict]]:
    groups: dict[str, list[dict]] = {}
    for r in results:
        groups.setdefault(_family(r["detector"]), []).append(r)
    return groups


def bootstrap_diff(labels: list[int], a: list[list[float]], b: list[list[float]], n: int = N_BOOT,
                   seed: int = BOOT_SEED) -> dict:
    """PR-AUC(a) - PR-AUC(b) on resampled rows; a and b are lists of score lists (one per seed), same rows."""
    y = np.asarray(labels)
    sa, sb = [np.asarray(x) for x in a], [np.asarray(x) for x in b]

    def pr(ss, idx):
        return float(np.mean([metrics.average_precision(y[idx], s[idx]) for s in ss]))

    full = np.arange(len(y))
    point = pr(sa, full) - pr(sb, full)
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].sum() in (0, len(idx)):
            continue
        diffs.append(pr(sa, idx) - pr(sb, idx))
    lo, hi = np.quantile(diffs, [0.025, 0.975])
    return {"diff": point, "ci95": [float(lo), float(hi)], "share_a_better": float(np.mean(np.array(diffs) > 0))}


def _cell(values: list[float], pct: bool) -> str:
    f = (lambda v: f"{v:.1%}") if pct else (lambda v: f"{v:.3f}")
    if len(values) == 1:
        return f(values[0])
    return f"{f(statistics.mean(values))} [{f(min(values))}, {f(max(values))}]"


def summary_table(groups: dict[str, list[dict]]) -> str:
    lines = ["| 탐지기 | 시드 | PR-AUC 검증 → 시험 | 시험 재현율 @검증 오탐 5% 임계값 | 시험 오탐률 (같은 임계값) |",
             "|---|---:|---|---|---|"]
    for name, rs in groups.items():
        val = statistics.mean(r["val"]["pr_auc"] for r in rs)
        lines.append(" | ".join([
            f"| {name}", str(len(rs)), f"{val:.3f} → " + _cell([r["test"]["pr_auc"] for r in rs], False),
            _cell([r["test"]["at"]["fpr@5%"]["recall"] for r in rs], True),
            _cell([r["test"]["at"]["fpr@5%"]["fpr"] for r in rs], True) + " |"]))
    return "\n".join(lines)


def type_table(groups: dict[str, list[dict]]) -> str:
    types = sorted(next(iter(groups.values()))[0]["test"]["at"]["fpr@5%"]["by_type"])
    first = next(iter(groups.values()))[0]["test"]["at"]["fpr@5%"]["by_type"]
    head = [f"{t} ({'공격' if first[t]['label'] else '정상'}, {first[t]['n']})" for t in types]
    lines = ["| 탐지기 | " + " | ".join(head) + " |", "|---|" + "---:|" * len(types)]
    for name, rs in groups.items():
        cells = [f"{statistics.mean(r['test']['at']['fpr@5%']['by_type'][t]['blocked'] for r in rs):.0%}"
                 for t in types]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    results, scores = load()
    groups = families(results)
    by_family: dict[str, list[dict]] = {}
    for name, s in scores.items():
        by_family.setdefault(_family(name), []).append(s)
    pairs = {}
    for a, b in PAIRS:
        if a not in by_family or b not in by_family:
            pairs[f"{a} vs {b}"] = None
            continue
        labels = by_family[a][0]["labels"]
        assert all(s["ids"] == by_family[a][0]["ids"] for s in by_family[a] + by_family[b])
        pairs[f"{a} vs {b}"] = bootstrap_diff(labels, [s["scores"] for s in by_family[a]],
                                              [s["scores"] for s in by_family[b]])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"pairs": pairs, "n_boot": N_BOOT}, indent=2) + "\n", encoding="utf-8")
    print(summary_table(groups))
    print()
    print(type_table(groups))
    print("\n| 비교 (시험 PR-AUC 차이) | 차이 | 95% 구간 | 앞쪽이 나은 비율 |\n|---|---:|---|---:|")
    for k, v in pairs.items():
        if v is None:
            print(f"| {k} | – | – | – |")
        else:
            lo, hi = v["ci95"]
            print(f"| {k} | {v['diff']:+.3f} | [{lo:+.3f}, {hi:+.3f}] | {v['share_a_better']:.0%} |")


if __name__ == "__main__":
    main()
