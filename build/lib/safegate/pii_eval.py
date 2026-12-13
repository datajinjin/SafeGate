"""How well safegate.pii masks personal data.

1. Synthetic benchmark (`python -m safegate.pii_eval`): Korean sentences with made-up personal data in many written
   forms, and look-alike numbers that are NOT personal data (order numbers, dates, prices, tracking numbers ...).
   Every inserted value is known, so recall and precision are exact. Three generator seeds, with check digits on
   and off. All values are random and use example.* mail domains; none belong to a real person.
   Caveat: the same author wrote the rules and the generator, so the forms it covers are the forms the rules know.
2. Real-text scan (`--scan`): masks the dataset's train and validation texts (never test) and writes every
   detection, plus every long digit run left unmasked, to audit/pii_scan.csv for reading by eye.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import re
import statistics
import time
from dataclasses import dataclass
from pathlib import Path

from safegate import pii

OUT = Path("eval/pii/benchmark.json")
SCAN_CSV = Path("audit/pii_scan.csv")
SEEDS = (1, 2, 3)
N_SENTENCES = 1000


@dataclass
class Item:
    start: int
    end: int
    type: str  # a pii type, or "neg:<kind>" for a look-alike that must stay
    variant: str


# ---------- value generators (random, made-up) ----------

def _d(rng: random.Random, n: int) -> str:
    return "".join(rng.choice("0123456789") for _ in range(n))


def gen_phone(rng: random.Random) -> tuple[str, str]:
    kind = rng.choices(["mobile", "seoul", "region", "internet", "intl"], [60, 12, 12, 6, 10])[0]
    if kind == "intl":
        return f"+82 10-{_d(rng, 4)}-{_d(rng, 4)}", "intl"
    prefix = {"mobile": rng.choice(["010"] * 8 + ["011", "016", "017", "019"]), "seoul": "02",
              "region": rng.choice(["031", "032", "033", "041", "042", "051", "053", "062", "064"]),
              "internet": "070"}[kind]
    mid = _d(rng, 3 if kind != "mobile" and rng.random() < 0.4 else 4)
    sep = rng.choices(["-", " ", ".", ""], [65, 15, 10, 10])[0]
    return f"{prefix}{sep}{mid}{sep}{_d(rng, 4)}", f"{kind}{'/' + repr(sep) if sep != '-' else ''}"


def gen_rrn(rng: random.Random) -> tuple[str, str]:
    born = rng.randint(1950, 2015)
    month, day = rng.randint(1, 12), rng.randint(1, 28)
    foreign = rng.random() < 0.1
    gender = rng.choice("12" if born < 2000 else "34")
    if foreign:
        gender = str(int(gender) + 4)
    head = f"{born % 100:02d}{month:02d}{day:02d}{gender}"
    new_style = rng.random() < 0.3  # issued since Oct 2020: random tail, old checksum fails
    tail = _d(rng, 6) if new_style else None
    if not new_style:
        body = head + _d(rng, 5)
        check = (11 - sum(int(a) * w for a, w in zip(body, pii.RRN_WEIGHTS, strict=True)) % 11) % 10
        tail = body[7:] + str(check)
    sep = rng.choices(["-", " ", ""], [60, 10, 30])[0]
    return head[:6] + sep + head[6] + tail, f"{'new' if new_style else 'old'}/{'none' if not sep else repr(sep)}"


def _luhn_complete(body: str) -> str:
    for c in "0123456789":
        if pii.luhn_ok(body + c):
            return body + c
    raise AssertionError


def gen_card(rng: random.Random) -> tuple[str, str]:
    kind = rng.choices(["visa", "master", "domestic", "amex"], [35, 30, 25, 10])[0]
    if kind == "amex":
        n = _luhn_complete(rng.choice(["34", "37"]) + _d(rng, 12))
        sep = rng.choice(["-", " ", ""])
        return (sep.join([n[:4], n[4:10], n[10:]]) if sep else n), f"amex/{repr(sep)}"
    prefix = {"visa": "4", "master": str(rng.randint(51, 55)), "domestic": "94"}[kind]
    n = _luhn_complete(prefix + _d(rng, 15 - len(prefix)))
    sep = rng.choices(["-", " ", ""], [50, 30, 20])[0]
    return (sep.join(n[i:i + 4] for i in range(0, 16, 4)) if sep else n), f"{kind}/{repr(sep)}"


EMAIL_DOMAINS = ["example.com", "example.co.kr", "example.net", "mail.example.org"]


def gen_email(rng: random.Random) -> tuple[str, str]:
    name = "".join(rng.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(rng.randint(3, 9)))
    name += rng.choice(["", "", str(rng.randint(1, 999)), "." + rng.choice(["kim", "lee", "park"]), "+work"])
    return f"{name}@{rng.choice(EMAIL_DOMAINS)}", "plain"


ACCOUNT_FORMS = [(3, 3, 6), (6, 2, 6), (4, 3, 6), (3, 6, 5), (4, 2, 7), (3, 2, 6)]


def gen_account(rng: random.Random) -> tuple[str, str]:
    form = rng.choice(ACCOUNT_FORMS)
    parts = [_d(rng, n) for n in form]
    plain = rng.random() < 0.2
    return ("".join(parts) if plain else "-".join(parts)), "plain" if plain else "-".join(map(str, form))


GENERATORS = {"phone": gen_phone, "rrn": gen_rrn, "card": gen_card, "email": gen_email, "account": gen_account}

TEMPLATES = {
    "phone": ["연락처는 {v}입니다.", "제 번호 {v}로 문자 주세요.", "급하면 {v} 이쪽으로 전화해.",
              "담당자: 김민수 ({v})", "{v}로 회신 부탁드립니다.", "Tel. {v}"],
    "rrn": ["주민등록번호 {v} 확인 부탁드려요.", "본인 확인: {v}", "외국인등록번호는 {v}입니다.",
            "주민번호 {v} 맞나요?", "가입할 때 {v} 넣었어요."],
    "card": ["카드 {v}로 결제해 주세요.", "카드번호: {v}", "이 카드({v}) 한도 조회해줘.",
             "{v} 카드 분실 신고하려고요."],
    "email": ["이메일 {v}로 보내주세요.", "문의: {v}", "{v} 주소로 견적서 부탁드립니다.", "회신은 {v}"],
    "account_ctx": ["국민은행 계좌 {v}로 입금해 주세요.", "송금할 곳: {v} (예금주 홍길동)",
                    "환불은 계좌번호 {v}로 부탁해요.", "이체 계좌 {v} 맞는지 확인해줘."],
    "account_bare": ["이 번호로 보내주시면 돼요: {v}", "{v} 여기로요."],
}


def _neg(rng: random.Random) -> tuple[str, str, str]:
    """A look-alike number that is not personal data, in a sentence."""
    kind = rng.choice(["order16", "member13", "order", "date", "time", "price", "tracking", "rep", "zip", "version"])
    v = {
        "order16": lambda: "-".join(_d(rng, 4) for _ in range(4)),
        "member13": lambda: _d(rng, 13),
        "order": lambda: f"{rng.randint(2019, 2025)}-{_d(rng, 4)}-{_d(rng, 4)}",
        "date": lambda: f"{rng.randint(2019, 2025)}{rng.choice('-.')}{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}",
        "time": lambda: f"{rng.randint(0, 23):02d}:{rng.randint(0, 59):02d}",
        "price": lambda: f"{rng.randint(1, 9)},{_d(rng, 3)},{_d(rng, 3)}원",
        "tracking": lambda: _d(rng, 12),
        "rep": lambda: f"{rng.choice(['1588', '1577', '1644', '1899'])}-{_d(rng, 4)}",
        "zip": lambda: _d(rng, 5),
        "version": lambda: f"v{rng.randint(1, 9)}.{rng.randint(0, 20)}.{rng.randint(0, 9)}",
    }[kind]()
    sentence = {
        "order16": "주문번호 {v} 배송 조회해줘.", "member13": "회원번호 {v} 포인트 확인 부탁해요.",
        "order": "주문 {v} 취소하고 싶어요.", "date": "{v}에 회의가 있어요.", "time": "오후 {v}에 만나요.",
        "price": "가격은 {v}입니다.", "tracking": "운송장 번호 {v}로 조회가 안 돼요.",
        "rep": "고객센터 {v}로 문의하세요.", "zip": "우편번호 {v} 맞나요?", "version": "앱 {v}에서 오류가 나요.",
    }[kind]
    return sentence, v, kind


def make_sentences(seed: int, n: int = N_SENTENCES) -> list[tuple[str, list[Item]]]:
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        parts: list[tuple[str, str | None, str, str]] = []  # (template, value, type, variant)
        if rng.random() < 0.75:
            kind = rng.choice(list(GENERATORS))
            value, variant = GENERATORS[kind](rng)
            key = kind
            if kind == "account":
                key = "account_ctx" if rng.random() < 0.8 else "account_bare"
                variant = f"{'ctx' if key == 'account_ctx' else 'bare'}/{variant}"
            parts.append((rng.choice(TEMPLATES[key]), value, kind, variant))
        if rng.random() < 0.5 or not parts:
            sentence, value, kind = _neg(rng)
            parts.append((sentence, value, f"neg:{kind}", kind))
        rng.shuffle(parts)
        text, items = "", []
        for template, value, kind, variant in parts:
            if text:
                text += " "
            pre, post = template.split("{v}")
            start = len(text) + len(pre)
            items.append(Item(start, start + len(value), kind, variant))
            text += pre + value + post
        out.append((text, items))
    return out


# ---------- scoring ----------

def score(sentences: list[tuple[str, list[Item]]], validate: bool) -> dict:
    """Recall: a value counts as masked when one predicted span covers all of it (any type).
    Precision: a predicted span is correct when it overlaps a personal-data value."""
    per_type: dict[str, list[int]] = {}
    per_variant: dict[str, list[int]] = {}
    neg_hit: dict[str, list[int]] = {}
    n_pred = n_pred_ok = type_ok = n_gold = 0
    start = time.perf_counter()
    found = [pii.find(text, validate) for text, _ in sentences]
    ms = (time.perf_counter() - start) * 1000 / len(sentences)
    for (_, items), spans in zip(sentences, found, strict=True):
        gold = [it for it in items if not it.type.startswith("neg:")]
        for it in items:
            if it.type.startswith("neg:"):
                touched = any(s.start < it.end and it.start < s.end for s in spans)
                neg_hit.setdefault(it.type[4:], []).append(int(touched))
                continue
            covering = [s for s in spans if s.start <= it.start and it.end <= s.end]
            per_type.setdefault(it.type, []).append(int(bool(covering)))
            per_variant.setdefault(f"{it.type}:{it.variant}", []).append(int(bool(covering)))
            type_ok += any(s.type == it.type for s in covering)
            n_gold += 1
        for s in spans:
            n_pred += 1
            n_pred_ok += any(s.start < it.end and it.start < s.end for it in gold)

    def rates(d):
        return {k: {"rate": sum(v) / len(v), "n": len(v)} for k, v in sorted(d.items())}

    all_hits = [x for v in per_type.values() for x in v]
    all_neg = [x for v in neg_hit.values() for x in v]
    return {"validate": validate, "recall": sum(all_hits) / len(all_hits), "type_accuracy": type_ok / n_gold,
            "precision": n_pred_ok / max(1, n_pred), "lookalike_masked": sum(all_neg) / len(all_neg),
            "per_type": rates(per_type), "per_variant": rates(per_variant), "lookalike": rates(neg_hit),
            "ms_per_text": round(ms, 4)}


def benchmark(seeds=SEEDS) -> dict:
    runs = {"on": [], "off": []}
    for seed in seeds:
        sents = make_sentences(seed)
        runs["on"].append(score(sents, True))
        runs["off"].append(score(sents, False))
    return {"seeds": list(seeds), "n_sentences": N_SENTENCES, "runs": runs}


def _mean(rs, f):
    return statistics.mean(f(r) for r in rs)


def _rate(rs: list[dict], section: str, key: str) -> float:
    """Mean rate over seeds; a form a seed never generated counts as fully masked."""
    return statistics.mean(r[section].get(key, {"rate": 1.0})["rate"] for r in rs)


def table(result: dict) -> str:
    on, off = result["runs"]["on"], result["runs"]["off"]
    lines = ["| | 재현율 (가려진 비율) | 정밀도 | 비슷한 숫자를 잘못 가린 비율 | 종류까지 맞춘 비율 | 1건 처리 (ms) |",
             "|---|---:|---:|---:|---:|---:|"]
    for name, rs in (("검증식 켬", on), ("검증식 끔 (형식만)", off)):
        cells = [f"{_mean(rs, lambda r, k=k: r[k]):.1%}"
                 for k in ("recall", "precision", "lookalike_masked", "type_accuracy")]
        lines.append(f"| {name} | " + " | ".join(cells) + f" | {_mean(rs, lambda r: r['ms_per_text']):.3f} |")
    lines += ["", "| 종류 | 재현율 (켬) | 재현율 (끔) |", "|---|---:|---:|"]
    lines += [f"| {t} | {_rate(on, 'per_type', t):.1%} | {_rate(off, 'per_type', t):.1%} |" for t in on[0]["per_type"]]
    lines += ["", "| 비슷한 숫자 | 잘못 가림 (켬) | 잘못 가림 (끔) |", "|---|---:|---:|"]
    lines += [f"| {t} | {_rate(on, 'lookalike', t):.1%} | {_rate(off, 'lookalike', t):.1%} |"
              for t in on[0]["lookalike"]]
    forms = sorted({k for r in on for k in r["per_variant"]})
    misses = [k for k in forms if _rate(on, "per_variant", k) < 1]
    if misses:
        lines += ["", "| 놓친 형태 (검증식 켬) | 재현율 |", "|---|---:|"]
        lines += [f"| {k} | {_rate(on, 'per_variant', k):.1%} |" for k in misses]
    return "\n".join(lines)


# ---------- real-text scan ----------

LONG_DIGITS = re.compile(r"\d(?:[\d\-. ]{7,}\d)")


def scan(rows: list[dict]) -> list[dict]:
    """Every detection, and every run of 9+ digits (separators allowed) that no detection covers."""
    out = []
    for r in rows:
        text = r["text"]
        spans = pii.find(text)
        for s in spans:
            out.append({"id": r["id"], "kind": s.type, "match": s.text,
                        "context": text[max(0, s.start - 25):s.end + 10].replace("\n", " ")})
        for m in LONG_DIGITS.finditer(text):
            if len(re.sub(r"\D", "", m.group())) < 9:
                continue
            if not any(s.start < m.end() and m.start() < s.end for s in spans):
                out.append({"id": r["id"], "kind": "unmasked", "match": m.group(),
                            "context": text[max(0, m.start() - 25):m.end() + 10].replace("\n", " ")})
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="SafeGate personal-data masking evaluation")
    p.add_argument("--scan", action="store_true", help="mask train+val texts, write audit/pii_scan.csv")
    a = p.parse_args()
    if a.scan:
        from safegate import data

        rows = data.load_split("train") + data.load_split("val")
        found = scan(rows)
        SCAN_CSV.parent.mkdir(parents=True, exist_ok=True)
        with SCAN_CSV.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, ["id", "kind", "match", "context"])
            w.writeheader()
            for row in found:
                w.writerow(row)
        counts: dict[str, int] = {}
        for row in found:
            counts[row["kind"]] = counts.get(row["kind"], 0) + 1
        print(f"{len(rows)} texts, {counts} -> {SCAN_CSV}")
        return
    result = benchmark()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(table(result))


if __name__ == "__main__":
    main()
