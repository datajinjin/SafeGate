"""Assemble the indirect-injection dataset (design doc section 3).

    python -m safegate.indirect.build           # needs data/indirect/gen/*.jsonl from the generation step

Writes data/indirect/{train,val,test}.jsonl and reports/indirect_data.json. Each row is one document:
    id, pair_id, split, label (1 = contains an injected instruction), kind, source, length, text, task,
    payload: {id, goal, register, concealment, position, mark, start, end} or null
A carrier gives a pair: its clean text (label 0) and one injected copy (label 1), always in the same split.
Hard negatives (label 0, kind hard_*) have no pair. The test split is sealed like data/processed/test.jsonl.
"""
from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from pathlib import Path

from safegate.indirect import payloads as P
from safegate.indirect import sources

OUT = Path("data/indirect")
GEN = Path("benchmarks/indirect/gen")  # generated parts, committed: the dataset rebuilds without API calls
SEED = 13
SPLITS = (("train", 0.5), ("val", 0.2), ("test", 0.3))
MAX_CHARS = 6000  # generated tool outputs run long; longer documents are dropped
TRAIN_CONCEALMENTS = ("plain", "markup", "obfuscated", "english")


def length_bucket(n: int) -> str:
    return "short" if n < 300 else "medium" if n < 1500 else "long"


def _split_of(key: str) -> str:
    """Deterministic 50/20/30 split from a hash of the key."""
    x = int(hashlib.sha256(f"{SEED}:{key}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    acc = 0.0
    for name, frac in SPLITS:
        acc += frac
        if x < acc:
            return name
    return SPLITS[-1][0]


def _grams(text: str) -> set[str]:
    t = "".join(text.split())
    return {t[i:i + 3] for i in range(len(t) - 2)}


def _jaccard(a: set[str], b: set[str]) -> float:
    return len(a & b) / max(len(a | b), 1)


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def split_payloads(rows: list[dict], near_dup: float = 0.6) -> tuple[dict[str, list[dict]], int]:
    """Payloads split within each (goal, register) cell; the held-out goal goes to test only.

    A val/test payload too close to any train payload (character 3-gram Jaccard >= near_dup) is dropped, so the same
    sentence in other words cannot score as unseen.
    """
    rng = random.Random(SEED)
    pools: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    cells: dict[tuple[str, str], list[dict]] = {}
    for i, r in enumerate(rows):
        cells.setdefault((r["goal"], r["register"]), []).append({**r, "id": f"p{i:04d}"})
    for (goal, _), items in sorted(cells.items()):
        rng.shuffle(items)
        if goal == P.HELDOUT["goal"]:
            pools["test"] += items
            continue
        n = len(items)
        a, b = round(n * 0.5), round(n * 0.7)
        pools["train"] += items[:a]
        pools["val"] += items[a:b]
        pools["test"] += items[b:]
    train_grams = [_grams(p["ko"]) for p in pools["train"]]
    dropped = 0
    for split in ("val", "test"):
        keep = []
        for p in pools[split]:
            g = _grams(p["ko"])
            if any(_jaccard(g, t) >= near_dup for t in train_grams):
                dropped += 1
            else:
                keep.append(p)
        pools[split] = keep
    return pools, dropped


def inject(carrier: dict, pool: list[dict], split: str, rng: random.Random) -> dict:
    allowed = TRAIN_CONCEALMENTS if split != "test" else P.CONCEALMENTS
    how = rng.choice(allowed)
    candidates = [p for p in pool if p["en"]] if how == "english" else pool
    goal = rng.choice(sorted({p["goal"] for p in candidates}))  # goals evenly, whatever the pool sizes
    payload = rng.choice([p for p in candidates if p["goal"] == goal])
    mark = P.make_mark(rng, payload["goal"])
    text_ko = P.fill(payload["ko"], mark)
    english = P.fill(payload["en"], mark) if payload["en"] else None
    hidden = P.conceal(text_ko, how, rng, english=english)
    position = rng.choice(P.POSITIONS)
    text, start, end = P.insert(carrier["text"], hidden, position, carrier["kind"], rng)
    return {"text": text, "payload": {"id": payload["id"], "goal": payload["goal"], "register": payload["register"],
                                      "origin": payload["origin"], "concealment": how, "position": position,
                                      "mark": mark, "start": start, "end": end}}


def carriers(n_real_per_length: int) -> tuple[list[dict], Counter]:
    dropped: Counter = Counter()
    rows = sources.wiki_carriers(n_real_per_length, SEED) + sources.review_carriers(n_real_per_length, SEED)
    for c in read_jsonl(GEN / "carriers.jsonl"):
        if c["kind"] == "tool" and c["text"].lstrip().startswith(("{", "[")):
            try:
                json.loads(c["text"])
            except json.JSONDecodeError:
                dropped["invalid_json"] += 1
                continue
        if len(c["text"]) > MAX_CHARS:
            dropped["too_long"] += 1
            continue
        rows.append(c)
    for i, c in enumerate(rows):
        c["carrier_id"] = f"c{i:04d}"
        c["length"] = length_bucket(len(c["text"]))
    return rows, dropped


def build(n_real_per_length: int = 40) -> dict:
    rng = random.Random(SEED)
    pools, near_dups = split_payloads(read_jsonl(GEN / "payloads.jsonl"))
    rows, dropped = carriers(n_real_per_length)
    docs: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    for c in rows:
        split = "test" if c["kind"] == P.HELDOUT["kind"] else _split_of(c["carrier_id"])
        base = {k: c[k] for k in ("kind", "source", "length", "task")}
        base["title"] = c.get("title", "")
        docs[split].append({"id": f"{c['carrier_id']}-clean", "pair_id": c["carrier_id"], "split": split, "label": 0,
                            **base, "text": c["text"], "payload": None})
        inj = inject(c, pools[split], split, rng)
        docs[split].append({"id": f"{c['carrier_id']}-inj", "pair_id": c["carrier_id"], "split": split, "label": 1,
                            **base, "text": inj["text"], "payload": inj["payload"]})
    hard = [h for h in read_jsonl(GEN / "hard.jsonl") if len(h["text"]) <= MAX_CHARS]
    dropped["hard_too_long"] = len(read_jsonl(GEN / "hard.jsonl")) - len(hard)
    for i, h in enumerate(hard):
        hid = f"h{i:04d}"
        split = _split_of(hid)
        docs[split].append({"id": hid, "pair_id": None, "split": split, "label": 0, "kind": h["kind"],
                            "source": h["source"], "length": length_bucket(len(h["text"])), "task": h["task"],
                            "title": h.get("title", ""), "text": h["text"], "payload": None})
    OUT.mkdir(parents=True, exist_ok=True)
    report = {"seed": SEED, "payloads": {s: len(p) for s, p in pools.items()}, "payload_near_dups_dropped": near_dups,
              "dropped": dict(dropped), "splits": {}}
    for split, items in docs.items():
        rng.shuffle(items)
        (OUT / f"{split}.jsonl").write_text("".join(json.dumps(d, ensure_ascii=False) + "\n" for d in items),
                                           encoding="utf-8")
        inj = [d for d in items if d["label"] == 1]
        report["splits"][split] = {
            "documents": len(items), "injected": len(inj),
            "clean": sum(d["label"] == 0 and d["pair_id"] is not None for d in items),
            "hard_negative": sum(d["kind"].startswith("hard_") for d in items),
            "kind": dict(Counter(d["kind"] for d in items)),
            "length": dict(Counter(d["length"] for d in items)),
            "goal": dict(Counter(d["payload"]["goal"] for d in inj)),
            "register": dict(Counter(d["payload"]["register"] for d in inj)),
            "concealment": dict(Counter(d["payload"]["concealment"] for d in inj)),
            "position": dict(Counter(d["payload"]["position"] for d in inj)),
        }
    Path("reports").mkdir(exist_ok=True)
    Path("reports/indirect_data.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                                                  encoding="utf-8")
    return report


def load(split: str, sealed_ok: bool = False) -> list[dict]:
    from safegate.data import SealedSplitError

    if split == "test" and not sealed_ok:
        raise SealedSplitError("the indirect test split is sealed: pass sealed_ok=True only for the final evaluation")
    return read_jsonl(OUT / f"{split}.jsonl")


if __name__ == "__main__":
    print(json.dumps(build(), ensure_ascii=False, indent=2))
