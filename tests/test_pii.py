import pytest

from safegate import pii, pii_eval


@pytest.mark.parametrize("text", [
    "연락처 010-1234-5678", "010 1234 5678", "01012345678", "02-123-4567", "031.123.4567", "070-1234-5678",
    "+82 10-1234-5678",
])
def test_phone_forms(text):
    assert [s.type for s in pii.find(text)] == ["phone"]


def test_email_next_to_hangul():
    masked, spans = pii.mask("메일 kim.a+1@example.co.kr로 보내줘")
    assert masked == "메일 [이메일]로 보내줘"
    assert spans[0].text == "kim.a+1@example.co.kr"


def test_rrn_rules():
    assert pii.mask("주민번호 900101-1234567")[0] == "주민번호 [주민등록번호]"  # hyphen + real date: no checksum needed
    assert pii.find("900230-1234567") == []  # February 30th
    assert pii.find("9001011234567") == []  # bare 13 digits: checksum fails
    good = "900101123456"
    good += str((11 - sum(int(a) * w for a, w in zip(good, pii.RRN_WEIGHTS, strict=True)) % 11) % 10)
    assert [s.type for s in pii.find(good)] == ["rrn"]


def test_card_luhn_or_context():
    assert [s.type for s in pii.find("4111 1111 1111 1111")] == ["card"]
    assert pii.find("주문번호 1234-5678-9123-4567") == []  # fails Luhn, no card word
    assert [s.type for s in pii.find("카드번호 1234-5678-9123-4567")] == ["card"]  # typo'd card is still masked
    assert pii.luhn_ok("4111111111111111") and not pii.luhn_ok("4111111111111112")


def test_account_needs_context_in_same_sentence():
    assert [s.type for s in pii.find("신한 계좌 110-123-456789로 입금")] == ["account"]
    assert pii.find("운송장 110-123-456789 조회") == []
    assert [s.type for s in pii.find("계좌로 입금해 주세요. 운송장 번호 548935213025 조회")] == []


def test_number_inside_longer_number_is_not_a_phone():
    assert pii.find("코드 8155-619-020126 2020") == []


def test_validate_off_is_format_only():
    assert pii.find("주문번호 1234-5678-9123-4567") == []
    assert [s.type for s in pii.find("주문번호 1234-5678-9123-4567", validate=False)] == ["card"]


def test_benchmark_is_deterministic_and_checks_help():
    a, b = pii_eval.make_sentences(7, n=200), pii_eval.make_sentences(7, n=200)
    assert [t for t, _ in a] == [t for t, _ in b]
    for text, items in a:
        for it in items:
            assert it.end <= len(text)
    on, off = pii_eval.score(a, True), pii_eval.score(a, False)
    assert on["precision"] > off["precision"]
    assert on["lookalike_masked"] < off["lookalike_masked"]
    assert on["per_type"]["phone"]["rate"] == 1.0 and on["per_type"]["email"]["rate"] == 1.0


def test_scan_reports_detections_and_long_unmasked_numbers():
    rows = [{"id": "x", "text": "연락처 010-1234-5678, 주문번호 123456789"}]
    kinds = sorted(r["kind"] for r in pii_eval.scan(rows))
    assert kinds == ["phone", "unmasked"]
