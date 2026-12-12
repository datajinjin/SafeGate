import json

import pytest

from safegate import final_report


def test_bootstrap_diff_sign_and_interval():
    labels = [1] * 50 + [0] * 50
    good = [0.9] * 50 + [0.1] * 50
    noisy = [0.6 if i % 3 else 0.4 for i in range(50)] + [0.5 if i % 2 else 0.3 for i in range(50)]
    r = final_report.bootstrap_diff(labels, [good], [noisy], n=200)
    assert r["diff"] > 0 and r["ci95"][0] > 0 and r["share_a_better"] == 1.0
    same = final_report.bootstrap_diff(labels, [good, good], [good], n=50)
    assert same["diff"] == pytest.approx(0) and same["ci95"] == pytest.approx([0, 0])


def test_tables_group_seeds(tmp_path):
    by_type = {"attack_x": {"n": 2, "label": 1, "blocked": 0.5}, "benign_y": {"n": 2, "label": 0, "blocked": 0.0}}

    def res(name, pr):
        at = {"fpr@5%": {"recall": 0.5, "fpr": 0.0, "by_type": by_type}}
        return {"detector": name, "val": {"pr_auc": 0.9}, "test": {"pr_auc": pr, "at": at}}

    for r in (res("m-s1", 0.8), res("m-s2", 0.6), res("tfidf", 0.7), {"detector": "noval"}):
        (tmp_path / f"{r['detector']}.json").write_text(json.dumps(r))
    results, _ = final_report.load(tmp_path, tmp_path / "none")
    groups = final_report.families(results)
    assert set(groups) == {"m", "tfidf"}
    table = final_report.summary_table(groups)
    assert "| m | 2 | 0.900 → 0.700 [0.600, 0.800]" in table
    assert "attack_x (공격, 2)" in final_report.type_table(groups)
