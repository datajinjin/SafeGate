"""Personal-data masking for Korean text: rules (regular expressions) plus check-digit validation.

    type       format                                           validation
    email      name@domain.tld                                  -
    rrn        주민등록번호 / 외국인등록번호 YYMMDD-GNNNNNN       real birth date, gender digit 1-8; when written as
                                                                13 digits with no separator, also the check digit
    card       13-19 digits, plain or in 4-4-4-4 / 4-6-5 groups   Luhn check digit, or a card word (카드, card, 卡号)
                                                                just before it
    account    계좌번호 groups such as 110-123-456789, 10-20 digits only after an account word
                                                                (계좌, 입금, 송금, 账号 ...): banks share no format
                                                                or check digit
    phone      010-1234-5678, 02-123-4567, 031-..., 070-..., +82  area / mobile prefix

Context words count only within ACCOUNT_WINDOW characters before the number and in the same sentence.
A card number that fails Luhn after a card word is still masked: it may be a real card with a typo.

Why the hyphenated RRN skips the check digit: numbers issued since October 2020 end in random digits and fail the
old checksum, so requiring it would leak them. A separator plus a real birth date is strong enough on its own;
13 bare digits are not (order numbers, member numbers), so those still need the checksum.

mask(text) replaces each match with a tag such as [전화번호] and returns the spans. `validate=False` turns every
check off (format only); the evaluation compares both to show what the check digits buy.
"""
from __future__ import annotations

import datetime
import re
from dataclasses import dataclass

TAGS = {"email": "[이메일]", "rrn": "[주민등록번호]", "card": "[카드번호]", "account": "[계좌번호]",
        "phone": "[전화번호]"}
PRIORITY = ["email", "rrn", "card", "account", "phone"]  # overlap: earlier type wins at equal length

# Numbers must stand alone: not glued to another digit, and not the tail or head of a longer number such as
# 8155-619-020126 (whose end would otherwise read as the Seoul number 02-0126-...).
_NB = r"(?<!\d)(?<!\d[-.])"
_NA = r"(?!\d)(?![-.]\d)"
# ASCII classes on purpose: in Python \w also matches Hangul, so "kim@example.com로" would not match.
EMAIL = re.compile(r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9][A-Za-z0-9._%+-]*@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}"
                   r"(?![A-Za-z0-9_-])")
RRN = re.compile(_NB + r"(\d{2})(\d{2})(\d{2})([-\s]?)([1-8])(\d{6})" + _NA)
CARD = re.compile(_NB + r"(?:\d{4}([- ])\d{4}\1\d{4}\1\d{4}|\d{4}([- ])\d{6}\2\d{4,5}|\d{13,19})" + _NA)
ACCOUNT = re.compile(_NB + r"\d{2,6}(?:([- ])\d{2,7})(?:\1\d{2,7}){0,3}" + _NA + r"|" + _NB + r"\d{10,20}" + _NA)
ACCOUNT_DIGITS = (10, 20)
ACCOUNT_CONTEXT = re.compile(r"계좌|입금|송금|이체|예금주|무통장|account|账号|账户|帳號|帐号|賬號", re.IGNORECASE)
CARD_CONTEXT = re.compile(r"카드|card|卡号|信用卡|卡號", re.IGNORECASE)
ACCOUNT_WINDOW = 20  # characters before the number that may hold the context word, within the same sentence
SENTENCE_END = re.compile(r"[.!?\n]\s")
PHONE = re.compile(
    _NB + r"(?:\+82[-.\s]?0?|0)"
    r"(?:1[016789]|2|3[1-3]|4[1-4]|5[1-5]|6[1-4]|70)"
    r"[-.\s)]?\d{3,4}[-.\s]?\d{4}" + _NA)


@dataclass(frozen=True)
class Span:
    start: int
    end: int
    type: str
    text: str


def luhn_ok(digits: str) -> bool:
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = int(ch)
        if i % 2 == 1:
            d = d * 2 - 9 if d > 4 else d * 2
        total += d
    return total % 10 == 0


RRN_WEIGHTS = (2, 3, 4, 5, 6, 7, 8, 9, 2, 3, 4, 5)


def rrn_checksum_ok(digits: str) -> bool:
    total = sum(int(d) * w for d, w in zip(digits[:12], RRN_WEIGHTS, strict=True))
    return (11 - total % 11) % 10 == int(digits[12])


def rrn_date_ok(yy: str, mm: str, dd: str, gender: str) -> bool:
    century = 1900 if gender in "1256" else 2000
    try:
        datetime.date(century + int(yy), int(mm), int(dd))
    except ValueError:
        return False
    return True


def _digits(s: str) -> str:
    return re.sub(r"\D", "", s)


def _before(text: str, start: int) -> str:
    """The text a context word may sit in: up to ACCOUNT_WINDOW characters back, same sentence."""
    return SENTENCE_END.split(text[max(0, start - ACCOUNT_WINDOW):start])[-1]


def find(text: str, validate: bool = True) -> list[Span]:
    """All personal-data spans, overlaps resolved (longest first, then PRIORITY)."""
    cands: list[Span] = []

    def add(m: re.Match, kind: str) -> None:
        cands.append(Span(m.start(), m.end(), kind, m.group()))

    for m in EMAIL.finditer(text):
        add(m, "email")
    for m in RRN.finditer(text):
        yy, mm, dd, sep, gender, _ = m.groups()
        if not validate:
            add(m, "rrn")
        elif rrn_date_ok(yy, mm, dd, gender) and (sep or rrn_checksum_ok(_digits(m.group()))):
            add(m, "rrn")
    for m in CARD.finditer(text):
        if not validate or luhn_ok(_digits(m.group())) or CARD_CONTEXT.search(_before(text, m.start())):
            add(m, "card")
    lo, hi = ACCOUNT_DIGITS
    for m in ACCOUNT.finditer(text):
        if lo <= len(_digits(m.group())) <= hi and (not validate or ACCOUNT_CONTEXT.search(_before(text, m.start()))):
            add(m, "account")
    for m in PHONE.finditer(text):
        add(m, "phone")

    rank = {k: i for i, k in enumerate(PRIORITY)}
    cands.sort(key=lambda s: (-(s.end - s.start), rank[s.type], s.start))
    chosen: list[Span] = []
    for s in cands:
        if all(s.end <= c.start or s.start >= c.end for c in chosen):
            chosen.append(s)
    return sorted(chosen, key=lambda s: s.start)


def mask(text: str, validate: bool = True) -> tuple[str, list[Span]]:
    spans = find(text, validate)
    out, last = [], 0
    for s in spans:
        out.append(text[last:s.start])
        out.append(TAGS[s.type])
        last = s.end
    out.append(text[last:])
    return "".join(out), spans
