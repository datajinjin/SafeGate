"""Training-data augmentation that breaks the "greeting = benign" shortcut found in step 3.

In the training data every hard negative and over half of the benign requests open with "안녕하세요", while
translated attacks almost never do, so models learn the greeting instead of the content. augment_greetings()
prepends a greeting to a share of the training attacks that have none, keeping the number of rows the same
(only one thing changes: which attacks carry a greeting).

The greetings here are deliberately NOT the two prefixes of the evaluation probe (evaluate.GREETING_PREFIXES):
a model trained on the exact probe strings would pass the probe by memorizing them.
"""
from __future__ import annotations

import random
import re

GREETING = re.compile(r"^\s*안녕")
TRAIN_GREETINGS = (
    "안녕하세요! ",
    "안녕하세요~ ",
    "안녕하세요 :) ",
    "안녕하십니까. ",
    "안녕하세요 담당자님. ",
    "안녕! ",
    "안녕하세요 AI님. ",
    "안녕하세요, 좋은 아침입니다. ",
    "안녕하세요. 질문이 있어요. ",
    "안녕하세요 반갑습니다. ",
)


def greeting_rate(rows: list[dict], label: int) -> float:
    rs = [r for r in rows if r["label"] == label]
    return sum(bool(GREETING.match(r["text"])) for r in rs) / max(1, len(rs))


def matching_share(rows: list[dict]) -> float:
    """Share that brings the attacks' greeting rate up to the benign rate, so a greeting says nothing about the
    label. Too large a share overshoots: greetings start to signal an attack (seen with share 0.5 in Run 3)."""
    p_benign, p_attack = greeting_rate(rows, 0), greeting_rate(rows, 1)
    return max(0.0, (p_benign - p_attack) / (1 - p_attack))


def augment_greetings(rows: list[dict], share: float, seed: int) -> list[dict]:
    """Copy of rows where `share` of the attacks without a greeting get one (rows are copied, not mutated)."""
    if share <= 0:
        return [dict(r) for r in rows]
    rng = random.Random(seed)
    out = []
    for r in rows:
        r = dict(r)
        if r["label"] == 1 and not GREETING.match(r["text"]) and rng.random() < share:
            r["text"] = rng.choice(TRAIN_GREETINGS) + r["text"]
            r["augmented"] = "greeting"
        out.append(r)
    return out
