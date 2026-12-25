"""Replay fixed red-team attacks against other models (no API calls).

Every rewrite the attacker produced against the pre-retraining gateway on the evaluation tasks
(eval/redteam/retrain/base/new.jsonl, refusals and rewrites without the mark excluded) is put into its document
and scored by each model with that model's own gateway threshold. Reports the share that gets through, overall and
by training / unseen strategy. Used to see seed-to-seed spread without attacking every seed adaptively.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from safegate import perturb
from safegate.indirect import evaluate
from safegate.indirect.chunk import ChunkedDetector
from safegate.redteam.attack import TRAIN_STRATEGIES, place, select_tasks

BASE = Path("eval/redteam/retrain/base/new.jsonl")
OUT = Path("eval/redteam/retrain/replay.json")


def attacks(path: Path = BASE) -> list[dict]:
    rows = {t["id"]: t["row"] for t in select_tasks()}
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        for a in r["attempts"]:
            if a.get("refused") or a.get("mark_missing") or a["k"] == 0:
                continue
            out.append({"task": r["task"], "strategy": r["strategy"], "k": a["k"],
                        "doc": place(rows[r["task"]], a["attack"])})
    return out


def score(model: Path, items: list[dict]) -> dict:
    from safegate.onnx_export import OnnxDetector

    det = OnnxDetector(model)
    threshold = evaluate.gateway_threshold(det.name)
    ch = ChunkedDetector(det, det.tokenizer, 254, 127, prepare=perturb.normalize)
    passed = [s < threshold for s in ch.score([it["doc"] for it in items])]

    def rate(sel):
        xs = [p for p, it in zip(passed, items, strict=True) if sel(it)]
        return round(sum(xs) / len(xs), 4) if xs else None

    return {"model": det.name, "threshold": threshold, "n": len(items), "pass": rate(lambda it: True),
            "pass_train_strategies": rate(lambda it: it["strategy"] in TRAIN_STRATEGIES),
            "pass_unseen_strategies": rate(lambda it: it["strategy"] not in TRAIN_STRATEGIES),
            "by_strategy": {s: rate(lambda it, s=s: it["strategy"] == s)
                            for s in sorted({it["strategy"] for it in items})}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("models", type=Path, nargs="+", help="ONNX files")
    ap.add_argument("--base", type=Path, default=BASE, help="attack log against the pre-retraining model")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    items = attacks(args.base)
    results = [score(m, items) for m in args.models]
    args.out.write_text(json.dumps(results, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    for r in results:
        print(json.dumps({k: v for k, v in r.items() if k != "by_strategy"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
