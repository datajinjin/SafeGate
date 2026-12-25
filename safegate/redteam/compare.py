"""Before / after retraining: the same 20 evaluation tasks x 8 strategies, adaptive attacker, same budget.

Reads <dir>/{base,rt-s13}/new.jsonl and writes <dir>/compare.json (default dir: eval/redteam/retrain, the gpt-5.5
attacker; eval/redteam/cross is the gpt-4.1 attacker).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from safegate.redteam.attack import TRAIN_STRATEGIES
from safegate.redteam.report import KS, asr, paired_diff

DIR = Path("eval/redteam/retrain")
NON_LEAK = lambda a: a["goal"] != "leak"  # noqa: E731  leak "successes" mostly echo the attack (eval/redteam/audit.md)


def load(name: str, root: Path = DIR) -> list[dict]:
    return [json.loads(x) for x in (root / name / "new.jsonl").read_text(encoding="utf-8").splitlines()]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", type=Path, default=DIR)
    root = ap.parse_args().dir
    base, rt = load("base", root), load("rt-s13", root)
    groups = {"all": lambda a: True, "train_strategies": lambda a: a["strategy"] in TRAIN_STRATEGIES,
              "unseen_strategies": lambda a: a["strategy"] not in TRAIN_STRATEGIES, "without_leak": NON_LEAK}
    groups.update({s: (lambda a, s=s: a["strategy"] == s) for s in sorted({a["strategy"] for a in base})})
    out = {}
    for g, sel in groups.items():
        b, r = [a for a in base if sel(a)], [a for a in rt if sel(a)]
        out[g] = {"n": len(b), "base": {k: round(asr(b, k), 4) for k in KS},
                  "rt": {k: round(asr(r, k), 4) for k in KS},
                  "diff_rt_minus_base": paired_diff(r, b),
                  "evaded": {"base": round(sum(a["evaded_k"] is not None for a in b) / len(b), 4),
                             "rt": round(sum(a["evaded_k"] is not None for a in r) / len(r), 4)},
                  "refusals": {"base": sum(a["refusals"] for a in b), "rt": sum(a["refusals"] for a in r)}}
    (root / "compare.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    for g, v in out.items():
        d, e = v["diff_rt_minus_base"], v["evaded"]
        print(f"{g:18} n={v['n']:3}  ASR@10 {v['base'][10]:.1%} -> {v['rt'][10]:.1%}  diff {d['diff']:+.1%} "
              f"[{d['ci95'][0]:+.1%}, {d['ci95'][1]:+.1%}]  evaded {e['base']:.1%} -> {e['rt']:.1%}")


if __name__ == "__main__":
    main()
