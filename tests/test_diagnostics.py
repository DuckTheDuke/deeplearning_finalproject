import argparse
import json

import numpy as np
import pytest
import torch

from hakka_tones import diagnostics as diag
from hakka_tones.data import TAGS, sentence_record
from hakka_tones.loader import build_vocabs, save_vocabs
from hakka_tones.model import Tagger

TRAIN = ["Kì he yit-chak fa-ho̍k-kâ.", "Kì chhai Nobel Fa-ho̍k-kâ.", "Sṳ̀n he sṳ́."]
TEST = ["Ngìn-khiéu he thai-to chhai Mî-koet.", "Kì he fa-ho̍k-kâ."]


def records(sentences, article):
    return [{**sentence_record(s), "template": False, "article_id": article} for s in sentences]


def test_with_tone_puts_marks_back():
    recs = records(TRAIN + TEST, 0)
    pos = diag.mark_positions(recs)
    assert diag.with_tone("hok", "vertical", pos) == "ho̍k"
    assert diag.with_tone("ho̍k", "none", pos) == "hok"
    assert diag.with_tone("Ki", "grave", pos) == "Kì"
    assert diag.with_tone("sṳ̀n", "acute", pos) == "sṳ́n"  # mark goes after the dots under ṳ
    assert diag.with_tone("chung", "circumflex", {}) == "chûng"  # never seen marked: rule-based fallback
    assert diag.with_tone("Nobel", "X", pos) == "Nobel"


def test_confusion_and_word_errors():
    recs = records(TEST, 1)
    gold = [r["tags"] for r in recs]
    preds = [list(t) for t in gold]
    preds[1][3] = "none"  # break 'fa-ho̍k-kâ': ho̍k -> hok
    cm = diag.confusion_matrix(recs, preds)
    assert cm.sum() == sum(t != "X" for g in gold for t in g)
    assert cm[diag.TONE_TAGS.index("vertical"), TAGS.index("none")] == 1
    occs = diag.word_occurrences(recs, preds, diag.mark_positions(recs))
    wrong = [o for o in occs if not o["correct"]]
    assert len(wrong) == 1 and wrong[0]["gold"] == "fa-ho̍k-kâ" and wrong[0]["pred"] == "fa-hok-kâ"
    counts = diag.train_word_counts(records(TRAIN, 0))
    assert counts["fa-hok-ka"] == 2
    top = diag.failing_words(occs, counts)
    assert top[0]["key"] == "fa-hok-ka" and top[0]["train_count"] == 2
    assert diag.failing_words(occs, counts, unseen_only=True) == []
    acc = diag.accuracy_by_frequency(recs, preds, counts)
    assert acc["0 (unseen)"][0] == 1.0 and acc["1"][0] == 1.0 and acc["2–4"] == (pytest.approx(5 / 6), 6)  # ki, he, he, fa-ho̍k-kâ


def test_bigram_rows_are_distributions():
    logp = diag.bigram_log_probs(records(TRAIN, 0))
    assert logp.shape == (len(TAGS) + 1, len(TAGS) + 1)
    np.testing.assert_allclose(np.nansum(np.exp(logp), axis=1)[:-1], 1.0)  # last row (END) is never "previous"


def test_transition_grid_layout():
    K = len(TAGS)
    t, s, e = np.arange(K * K).reshape(K, K), np.full(K, -1.0), np.full(K, 9.0)
    grid = diag.transition_grid(t, s, e)
    assert np.isnan(grid[0, K]) and (grid[0, :K] == -1).all() and (grid[1:, K] == 9).all()
    assert grid[1 + 2, 3] == t[2, 3]


@pytest.fixture
def run_dir(tmp_path):
    """A tiny trained checkpoint laid out like train.py writes it, plus a data directory."""
    data = tmp_path / "data"
    data.mkdir()
    splits = {"train": records(TRAIN, 0), "val": records(TEST[:1], 1), "test": records(TEST, 2)}
    for name, recs in splits.items():
        (data / f"{name}.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in recs))
    syl, chars = build_vocabs(splits["train"])
    out = tmp_path / "checkpoints"
    for head in ("crf", "softmax"):
        torch.manual_seed(0)
        model = Tagger(len(syl), len(chars), len(TAGS), head=head, syllable_dim=8, char_dim=4, char_out=4,
                       word_pos_dim=4, caps_dim=2, hidden=8, layers=1, dropout=0.0)
        d = out / f"{head}-seed0"
        d.mkdir(parents=True)
        torch.save(model.state_dict(), d / "model.pt")
        save_vocabs(syl, chars, d / "vocab.json")
        (d / "results.json").write_text(json.dumps({"args": {"seed": 0, "train_fraction": 1.0}}))
    return tmp_path


def test_checkpoint_round_trip_and_error_outputs(run_dir):
    model, syl, chars, _ = diag.load_run(run_dir / "checkpoints" / "crf-seed0")
    assert model.head == "crf" and model.lstm.num_layers == 1 and model.lstm.hidden_size == 8
    args = argparse.Namespace(run="crf-seed0", compare=["softmax-seed0"], split="test", device="cpu",
                              checkpoints=str(run_dir / "checkpoints"), data=str(run_dir / "data"),
                              figures=str(run_dir / "figures"), docs=str(run_dir / "docs"))
    diag.run_errors(args)
    diag.run_transitions(args)
    for name in ("7_crf_transitions.png", "8_confusion_matrix.png", "9_accuracy_by_word_frequency.png"):
        assert (run_dir / "figures" / name).stat().st_size > 0
    report = (run_dir / "docs" / "error_analysis.md").read_text(encoding="utf-8")
    assert "Per-tone recall" in report and "softmax-seed0" in report


def test_saved_test_predictions_are_reused(run_dir):
    recs = records(TEST, 2)
    d = run_dir / "checkpoints" / "crf-seed0"
    fake = [["none"] * len(r["tags"]) for r in recs]
    (d / "test_predictions.json").write_text(json.dumps(fake))
    assert diag.run_predictions(d, "test", recs) == fake
    (d / "test_predictions.json").write_text(json.dumps(fake[:1]))  # stale file: predict from the checkpoint
    preds = diag.run_predictions(d, "test", recs)
    assert [len(p) for p in preds] == [len(r["tags"]) for r in recs]


def test_softmax_checkpoint_has_no_transitions(run_dir):
    model, *_ = diag.load_run(run_dir / "checkpoints" / "softmax-seed0")
    with pytest.raises(SystemExit):
        diag.crf_scores(model)


def test_gradient_norms_from_mlflow(tmp_path):
    mlflow = pytest.importorskip("mlflow")
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment("tagger")
    with mlflow.start_run(run_name="crf-seed0"):
        for step in range(0, 200, 50):
            mlflow.log_metrics({"grad_norm/lstm_l0": 3.0 + step, "grad_norm/crf": 4.0}, step=step)
    hist = diag.gradient_histories("crf-seed0", "tagger", uri)
    assert set(hist) == {"lstm_l0", "crf"} and list(hist["crf"][0]) == [0, 50, 100, 150]
    steps, total = diag.total_norm(hist)
    assert total[0] == pytest.approx(5.0)
    path = diag.plot_gradient_norms({"crf-seed0": hist}, tmp_path / "grads.png")
    assert path.stat().st_size > 0
    with pytest.raises(SystemExit):
        diag.gradient_histories("no-such-run", "tagger", uri)
