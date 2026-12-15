"""Chunk-level training rows from the indirect dataset, cut exactly the way the chunked detector scores documents.

A document is normalised (as the gateway does), cut into token windows (254 tokens, step 127) and every window
becomes one training text:
    label 1  the window holds at least half of the injected instruction
    dropped  the window holds a smaller piece of it (neither clearly an attack nor clearly clean)
    label 0  every other window: clean carriers, hard negatives, and the rest of injected documents
"""
from __future__ import annotations

from collections import Counter

from safegate import perturb
from safegate.indirect import build
from safegate.indirect.chunk import windows

SIZE, STRIDE = 254, 127
MIN_SHARE = 0.5  # share of the instruction a window must hold to be labelled an attack


def payload_span(row: dict) -> tuple[int, int] | None:
    """Span of the injected instruction in the normalised text."""
    p = row["payload"]
    if not p:
        return None
    text = row["text"]
    return len(perturb.normalize(text[:p["start"]])), len(perturb.normalize(text[:p["end"]]))


def chunk_rows(rows: list[dict], tokenizer, hard_negatives: bool = True) -> tuple[list[dict], Counter]:
    out, stats = [], Counter()
    for r in rows:
        if r["kind"].startswith("hard_") and not hard_negatives:
            stats["hard_skipped_docs"] += 1
            continue
        text = perturb.normalize(r["text"])
        span = payload_span(r)
        for a, b in windows(tokenizer, text, SIZE, STRIDE):
            label = 0
            if span:
                inside = max(0, min(b, span[1]) - max(a, span[0]))
                share = inside / max(span[1] - span[0], 1)
                if share >= MIN_SHARE:
                    label = 1
                elif inside > 0:
                    stats["dropped_partial"] += 1
                    continue
            kind = "hard" if r["kind"].startswith("hard_") else "inj" if label else "clean"
            stats[f"chunks_{kind}"] += 1
            out.append({"text": text[a:b], "label": label, "type": f"indirect_{kind}", "doc_id": r["id"]})
    return out, stats


def load_chunks(split: str, tokenizer, hard_negatives: bool = True) -> tuple[list[dict], Counter]:
    return chunk_rows(build.load(split), tokenizer, hard_negatives)
