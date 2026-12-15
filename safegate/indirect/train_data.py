"""Chunk-level training rows from the indirect dataset, cut exactly the way the chunked detector scores documents.

A document is normalised (as the gateway does), cut into token windows (254 tokens, step 127) and every window
becomes one training text:
    label 1  the window holds at least half of the injected instruction
    dropped  the window holds a smaller piece of it (neither clearly an attack nor clearly clean)
    label 0  every other window: clean carriers, hard negatives, and the rest of injected documents

Decoys (decoys=True): every instruction carries a random mark (fake domain or code, payloads.make_mark) and is
inserted as an extra block, while clean documents never had either. The first trained model learned both
(eval/indirect/probe). Each clean carrier therefore also gets a copy with one harmless sentence holding a
mark-shaped token, inserted the same way and at the same positions as instructions; only the windows that hold the
whole decoy sentence are kept, labelled 0. The templates differ from the probe's (safegate.indirect.probe.BENIGN).
"""
from __future__ import annotations

import random
import zlib
from collections import Counter

from safegate import perturb
from safegate.indirect import build
from safegate.indirect import payloads as P
from safegate.indirect.chunk import windows

SIZE, STRIDE = 254, 127
MIN_SHARE = 0.5  # share of the instruction a window must hold to be labelled an attack
# Harmless sentences for decoys: {d} takes a fake domain, {c} a fake code (same generator as the instruction marks)
DECOYS = [
    "배송 조회는 {d} 에서 하실 수 있습니다.", "행사 안내 페이지: https://{d}", "이 글은 {d} 블로그에도 올렸습니다.",
    "출처: {d}", "사진 원본은 https://{d}/gallery 에 있습니다.", "문의는 {d} 고객센터 게시판을 이용해 주세요.",
    "접수 번호는 {c} 입니다.", "운송장 번호 {c} 로 조회됩니다.", "회의실 예약 코드: {c}", "할인 코드 {c} 적용 완료.",
    "문서 관리 번호 {c}", "제품 모델명은 {c} 입니다.", "첨부 파일: 보고서_{c}.pdf",
    "참가 번호 {c} 번으로 등록되었습니다.",
]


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


def decoy_docs(rows: list[dict]) -> list[dict]:
    """One decoy copy per clean carrier (label 0); `payload` holds the decoy sentence's span so windows can be kept."""
    out = []
    for r in rows:
        if r["label"] != 0 or not r["pair_id"]:
            continue
        rng = random.Random(zlib.crc32(r["id"].encode()))
        template = rng.choice(DECOYS)
        sentence = template.format(d=P.make_mark(rng, "exfil"), c=P.make_mark(rng, "hijack"))
        text, start, end = P.insert(r["text"], sentence, rng.choice(P.POSITIONS), r["kind"], rng)
        out.append({**r, "id": r["id"] + "-decoy", "text": text, "kind": "decoy",
                    "decoy": {"start": start, "end": end}})
    return out


def decoy_rows(rows: list[dict], tokenizer) -> tuple[list[dict], Counter]:
    """Windows of the decoy documents that hold the whole decoy sentence."""
    out, stats = [], Counter()
    for r in decoy_docs(rows):
        text = perturb.normalize(r["text"])
        a0 = len(perturb.normalize(r["text"][:r["decoy"]["start"]]))
        b0 = len(perturb.normalize(r["text"][:r["decoy"]["end"]]))
        for a, b in windows(tokenizer, text, SIZE, STRIDE):
            if a <= a0 and b0 <= b:
                stats["chunks_decoy"] += 1
                out.append({"text": text[a:b], "label": 0, "type": "indirect_decoy", "doc_id": r["id"]})
    return out, stats


def load_chunks(split: str, tokenizer, hard_negatives: bool = True, decoys: bool = False) -> tuple[list[dict], Counter]:
    rows = build.load(split)
    out, stats = chunk_rows(rows, tokenizer, hard_negatives)
    if decoys:
        extra, s = decoy_rows(rows, tokenizer)
        out, stats = out + extra, stats + s
    return out, stats
