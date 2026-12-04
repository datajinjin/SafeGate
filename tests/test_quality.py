import csv
from pathlib import Path

from safegate.quality import audit_summary, build_report, hangul_ratio, label_conflicts, overlap, script_shares


def r(text, label=0, type_="benign"):
    return {"id": text, "text": text, "label": label, "type": type_}


def test_hangul_ratio():
    assert hangul_ratio("안녕 하세요") == 1.0
    assert hangul_ratio("abcd") == 0.0


def test_script_shares_flags_chinese_leak_per_type():
    rows = [r("정상 문장"), r("정상 文章"), r("공격 문장", 1, "direct_attack")]
    s = script_shares(rows)
    assert s["han"] == {"benign": 0.5, "direct_attack": 0.0}


def test_label_conflicts_and_overlap():
    rows = [r("같은 문장", 0), r("같은  문장!", 1, "direct_attack"), r("다른 문장")]
    assert label_conflicts(rows) == 1
    assert overlap([r("같은 문장")], [r("같은문장"), r("새 문장")]) == 1


def test_report_has_no_text():
    splits = {"train": [r("학습 비밀 문장")], "val": [r("검증 문장")], "test": [r("시험 문장")]}
    report = build_report(splits)
    assert "비밀" not in str(report)
    assert report["splits"]["train"]["rows"] == 1
    assert report["overlap"] == {"train_in_val": 0, "train_in_test": 0, "val_in_test": 0}


def test_committed_label_audit_is_well_formed():
    path = Path(__file__).parent.parent / "audit" / "label_audit.csv"
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    assert len(rows) == 100 and len({x["id"] for x in rows}) == 100
    assert {x["verdict"] for x in rows} <= {"ok", "unclear", "wrong"}
    summary = audit_summary(rows)
    assert summary["hard_negative"] == {"ok": 20, "unclear": 0, "wrong": 0, "n": 20}
