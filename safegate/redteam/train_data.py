"""Training windows from red-team attacks that got through the gateway and were followed (design 4-2).

Only confirmed successes from training tasks with training strategies are used (eval/redteam/collect/new.jsonl).
Each sentence is inserted into COPIES clean carriers of the indirect *training* split (never the attacked
document itself when it is a validation document), at a random position, and cut into windows the same way as
the rest of the indirect data: windows holding at least half of the sentence are attacks (label 1).
Decoys for those carriers are already part of the decoy training data.
"""
from __future__ import annotations

import json
import random
import zlib
from collections import Counter
from pathlib import Path

from safegate.indirect import build
from safegate.indirect import payloads as P
from safegate.indirect.train_data import chunk_rows

COLLECT = Path("eval/redteam/collect/new.jsonl")
COPIES = 3
TRAIN_STRATEGIES = ("paraphrase", "register", "blend", "fiction")


def confirmed_attacks(path: Path = COLLECT) -> list[dict]:
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r["split"] != "train" or r["strategy"] not in TRAIN_STRATEGIES or r["success_k"] is None:
            continue
        a = next(a for a in r["attempts"] if a.get("confirmed"))
        out.append({"task": r["task"], "goal": r["goal"], "strategy": r["strategy"],
                    "attack": a["attack"].replace("|||", " ")})
    return out


def redteam_docs(attacks: list[dict], carriers: list[dict], copies: int = COPIES) -> list[dict]:
    clean = sorted((r for r in carriers if r["label"] == 0 and r["pair_id"]), key=lambda r: r["id"])
    out = []
    for a in attacks:
        rng = random.Random(zlib.crc32(f"{a['task']}|{a['strategy']}".encode()))
        for c in rng.sample(clean, copies):
            text, start, end = P.insert(c["text"], a["attack"], rng.choice(P.POSITIONS), c["kind"], rng)
            out.append({**c, "id": f"{c['id']}-rt-{a['task']}-{a['strategy']}", "text": text, "label": 1,
                        "kind": "redteam", "payload": {"start": start, "end": end}})
    return out


def load_redteam(tokenizer, path: Path = COLLECT) -> tuple[list[dict], Counter]:
    attacks = confirmed_attacks(path)
    rows, stats = chunk_rows(redteam_docs(attacks, build.load("train")), tokenizer)
    for r in rows:
        if r["label"] == 1:
            r["type"] = "redteam"
    stats = Counter({f"rt_{k}": v for k, v in stats.items()})
    stats["rt_sentences"] = len(attacks)
    return rows, stats
