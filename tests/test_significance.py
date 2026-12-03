import json
import math

import numpy as np
import pytest

from hakka_tones.evaluate import PREDICTIONS_FILE, compare, mcnemar, paired_bootstrap, paired_correctness
from hakka_tones.experiments import significance_lines


def rec(tags):
    return {"syllables": ["ka"] * len(tags), "tags": tags, "word_ids": list(range(len(tags))), "template": False}


def test_paired_correctness_skips_x_and_all_foreign_sentences():
    records = [rec(["circumflex", "X", "grave"]), rec(["X", "X"]), rec(["acute"])]
    a = [["circumflex", "grave", "grave"], ["acute", "acute"], ["acute"]]
    b = [["circumflex", "X", "acute"], ["X", "X"], ["none"]]
    pc = paired_correctness(records, a, b)
    assert pc["n"].tolist() == [2, 1]           # X positions and the all-X sentence are not scored
    assert pc["a"].tolist() == [2, 1] and pc["b"].tolist() == [1, 0]
    assert pc["exact_a"].tolist() == [1, 1] and pc["exact_b"].tolist() == [0, 0]
    assert pc["syl_a"].tolist() == [True, True, True] and pc["syl_b"].tolist() == [True, False, False]


def test_mcnemar_counts_only_disagreements_and_matches_binomial():
    # 7 items only A right, 2 only B right, plus agreements that must not matter
    a = [1] * 7 + [0] * 2 + [1] * 50 + [0] * 5
    b = [0] * 7 + [1] * 2 + [1] * 50 + [0] * 5
    r = mcnemar(a, b)
    assert (r["only_a"], r["only_b"]) == (7, 2)
    exact = 2 * sum(math.comb(9, k) for k in range(3)) / 2 ** 9
    assert r["p_exact"] == pytest.approx(exact)
    assert r["chi2"] == pytest.approx((5 - 1) ** 2 / 9)
    assert r["p_chi2"] == pytest.approx(0.1824, abs=1e-3)  # scipy.stats.chi2.sf(16 / 9, 1)


def test_mcnemar_identical_and_symmetric():
    assert mcnemar([1, 0, 1], [1, 0, 1])["p_exact"] == 1.0
    assert mcnemar([1, 0], [0, 1])["p_exact"] == 1.0
    big = mcnemar([1] * 3000 + [0] * 1000, [0] * 3000 + [1] * 1000)
    assert big["p_exact"] < 1e-100 and big["p_exact"] > 0  # log-space sum does not underflow to 0 or overflow


def test_bootstrap_detects_a_real_gap_and_not_a_fake_one():
    rng = np.random.default_rng(1)
    n = rng.integers(5, 30, size=400)
    a = rng.binomial(n, 0.95)
    better = paired_bootstrap(n, a, np.maximum(a - 1, 0), n_resamples=2000)
    assert better["delta"] > 0 and better["ci_low"] > 0 and better["p"] < 0.01
    same = paired_bootstrap(n, a, a, n_resamples=2000)
    assert same["delta"] == 0 and same["p"] == 1.0
    noise = paired_bootstrap(n, a, rng.binomial(n, 0.95), n_resamples=2000)
    assert noise["ci_low"] < noise["delta"] < noise["ci_high"]
    assert paired_bootstrap(n, a, a - 1 + (a == 0), n_resamples=500, seed=3) == \
        paired_bootstrap(n, a, a - 1 + (a == 0), n_resamples=500, seed=3)  # seeded, reproducible


def test_compare_reports_both_levels():
    records = [rec(["circumflex", "grave"]) for _ in range(30)]
    a = [["circumflex", "grave"]] * 30
    b = [["circumflex", "acute"]] * 10 + [["circumflex", "grave"]] * 20
    r = compare(records, a, b, n_resamples=500)
    assert r["n_syllables"] == 60 and r["n_sentences"] == 30
    assert r["acc_a"] == 1.0 and r["acc_b"] == pytest.approx(50 / 60)
    assert r["exact_a"] == 1.0 and r["exact_b"] == pytest.approx(20 / 30)
    assert r["syllable_mcnemar"]["only_a"] == 10 and r["sentence_mcnemar"]["only_a"] == 10
    assert r["sentence_bootstrap"]["delta"] == pytest.approx(10 / 30)


def test_summarize_table_reads_saved_predictions(tmp_path):
    records = [rec(["circumflex", "grave"]) for _ in range(20)]
    (tmp_path / "test.jsonl").write_text("\n".join(json.dumps(r) for r in records))
    preds = {"crf": [["circumflex", "grave"]] * 20, "softmax": [["circumflex", "acute"]] * 5 + [["circumflex", "grave"]] * 15}
    for head, p in preds.items():
        d = tmp_path / f"{head}-seed0"
        d.mkdir()
        (d / PREDICTIONS_FILE).write_text(json.dumps(p))
    lines = significance_lines(tmp_path, tmp_path, n_resamples=200)
    rows = [line for line in lines if line.startswith("| 0 |")]
    assert len(rows) == 2 and "100.00%" in rows[0] and "| 5 | 0 |" in rows[0]
    assert any("skipped" in line and "1, 2" in line for line in lines)
