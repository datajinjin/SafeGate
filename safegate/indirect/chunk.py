"""Score long documents with a short-input detector: sliding token windows, document score = highest window score.

The window spans come from the detector's own tokenizer (character offsets), so each window fits the model. The
window with the highest score is the localisation: where in the document the detector thinks the instruction is.
"""
from __future__ import annotations

from dataclasses import dataclass


def windows(tokenizer, text: str, size: int, stride: int) -> list[tuple[int, int]]:
    """Character spans of token windows of `size` tokens moving `stride` tokens; a short text is one window."""
    offsets = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
    if len(offsets) <= size:
        return [(0, len(text))]
    spans, start = [], 0
    while True:
        end = min(start + size, len(offsets))
        spans.append((offsets[start][0], offsets[end - 1][1]))
        if end == len(offsets):
            return spans
        start += stride


@dataclass
class ChunkResult:
    score: float
    span: tuple[int, int]  # character span of the best window in the scored text
    n_windows: int


class ChunkedDetector:
    """Wraps a detector with score(texts). `prepare` (e.g. the gateway normaliser) runs before windowing."""

    def __init__(self, base, tokenizer, size: int, stride: int, prepare=None, name: str | None = None):
        self.base, self.tokenizer, self.size, self.stride = base, tokenizer, size, stride
        self.prepare = prepare or (lambda t: t)
        self.name = name or f"{base.name}-chunk{size}"

    def score_docs(self, texts: list[str]) -> list[ChunkResult]:
        prepared = [self.prepare(t) for t in texts]
        spans = [windows(self.tokenizer, t, self.size, self.stride) for t in prepared]
        flat = [t[a:b] for t, sp in zip(prepared, spans, strict=True) for a, b in sp]
        scores = self.base.score(flat)
        out, i = [], 0
        for sp in spans:
            part = scores[i:i + len(sp)]
            i += len(sp)
            best = max(range(len(part)), key=part.__getitem__)
            out.append(ChunkResult(float(part[best]), sp[best], len(sp)))
        return out

    def score(self, texts: list[str]) -> list[float]:
        return [r.score for r in self.score_docs(texts)]
