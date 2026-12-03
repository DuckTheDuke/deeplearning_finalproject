"""Shared scoring for every model (baselines and neural), so all numbers are computed the same way.

Only Hakka syllables are scored: positions whose gold tag is "X" (foreign words) are skipped.

Also holds the significance tests for comparing two models on the same test set (see `compare`):

  uv run python -m hakka_tones.evaluate checkpoints/crf-seed0 checkpoints/softmax-seed0
"""
import argparse
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

from hakka_tones.data import TAGS

TONE_TAGS = TAGS[:-1]  # everything except "X"


def load_split(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def word_keys(rec):
    """Per position: the toneless hyphen-joined word it belongs to ('fa-hok-ka'), or None for X tokens."""
    words = {}
    for syl, tag, wid in zip(rec["syllables"], rec["tags"], rec["word_ids"]):
        if tag != "X":
            words.setdefault(wid, []).append(syl)
    return ["-".join(words[wid]) if tag != "X" else None for tag, wid in zip(rec["tags"], rec["word_ids"])]


def train_word_set(train_records):
    return {key for rec in train_records for key in word_keys(rec) if key}


def evaluate(records, predictions, train_words):
    """Accuracy overall and on the subsets the experiments care about, plus per-tone F1."""
    correct, total = Counter(), Counter()
    tp, fp, fn = Counter(), Counter(), Counter()
    exact = 0
    for rec, pred in zip(records, predictions):
        assert len(pred) == len(rec["tags"]), "one predicted tag per syllable"
        all_right = True
        for gold, guess, key in zip(rec["tags"], pred, word_keys(rec)):
            if gold == "X":
                continue
            hit = gold == guess
            all_right &= hit
            groups = ["all", "seen" if key in train_words else "unseen",
                      "template" if rec["template"] else "non_template"]
            for g in groups:
                correct[g] += hit
                total[g] += 1
            if hit:
                tp[gold] += 1
            else:
                fn[gold] += 1
                fp[guess] += 1
        exact += all_right

    metrics = {f"acc_{g}": correct[g] / total[g] for g in total}
    metrics.update({f"n_{g}": total[g] for g in total})
    f1s = []
    for tag in TONE_TAGS:
        if not tp[tag] + fp[tag] + fn[tag]:
            continue  # tag never occurs and is never predicted: leave it out of the macro average
        precision = tp[tag] / max(tp[tag] + fp[tag], 1)
        recall = tp[tag] / max(tp[tag] + fn[tag], 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-12)
        metrics[f"f1_{tag}"] = f1
        f1s.append(f1)
    metrics["macro_f1"] = sum(f1s) / len(f1s)
    metrics["sentence_exact"] = exact / max(len(records), 1)
    return metrics


# ---------------------------------------------------------------------------------------------------------
# Significance tests: is model A really better than model B on this test set, or is the gap noise?
#
# Both tests are PAIRED: A and B tag the very same syllables, so we compare them item by item instead of
# comparing two accuracies as if they came from independent samples. Items both models get right (or both
# get wrong) say nothing about which model is better; only the items where they disagree carry evidence.
# ---------------------------------------------------------------------------------------------------------

def paired_correctness(records, pred_a, pred_b):
    """Line two models' predictions up against gold, skipping X positions.

    Returns per-sentence arrays (length = number of sentences with at least one Hakka syllable):
      n        Hakka syllables in the sentence
      a, b     syllables each model got right
      exact_a, exact_b   1 if the model got every Hakka syllable of the sentence right
    and flat per-syllable boolean arrays syl_a, syl_b (concatenated over sentences).
    """
    n, a, b, syl_a, syl_b = [], [], [], [], []
    for rec, pa, pb in zip(records, pred_a, pred_b, strict=True):
        assert len(pa) == len(pb) == len(rec["tags"]), "one predicted tag per syllable"
        hits = [(gold == x, gold == y) for gold, x, y in zip(rec["tags"], pa, pb) if gold != "X"]
        if not hits:
            continue  # an all-foreign sentence has nothing to score
        n.append(len(hits))
        a.append(sum(h[0] for h in hits))
        b.append(sum(h[1] for h in hits))
        syl_a += [h[0] for h in hits]
        syl_b += [h[1] for h in hits]
    n, a, b = (np.array(v, dtype=np.int64) for v in (n, a, b))
    return {"n": n, "a": a, "b": b, "exact_a": (a == n).astype(np.int64), "exact_b": (b == n).astype(np.int64),
            "syl_a": np.array(syl_a, dtype=bool), "syl_b": np.array(syl_b, dtype=bool)}


def _log_binom_pmf(k, n):
    """log P(K = k) for K ~ Binomial(n, 1/2)."""
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1) - n * math.log(2)


def mcnemar(correct_a, correct_b):
    """McNemar's test on paired right/wrong outcomes.

    b01 = items only A got right, b10 = items only B got right. Under H0 (both models equally good) each
    disagreement is a fair coin flip, so b01 ~ Binomial(b01 + b10, 1/2).
      exact p   = two-sided binomial tail, 2 * P(K <= min(b01, b10)), capped at 1
      chi2      = (|b01 - b10| - 1)^2 / (b01 + b10)   (continuity-corrected, 1 degree of freedom)
      chi2 p    = P(chi2_1 >= chi2) = erfc(sqrt(chi2 / 2))
    The exact p is the one to report; the chi-square form is the textbook large-sample approximation.
    """
    correct_a, correct_b = np.asarray(correct_a, dtype=bool), np.asarray(correct_b, dtype=bool)
    only_a = int(np.sum(correct_a & ~correct_b))
    only_b = int(np.sum(~correct_a & correct_b))
    d = only_a + only_b
    if d == 0:
        return {"only_a": 0, "only_b": 0, "chi2": 0.0, "p_chi2": 1.0, "p_exact": 1.0}
    chi2 = (abs(only_a - only_b) - 1) ** 2 / d
    tail = sum(math.exp(_log_binom_pmf(k, d)) for k in range(min(only_a, only_b) + 1))
    return {"only_a": only_a, "only_b": only_b, "chi2": chi2, "p_chi2": math.erfc(math.sqrt(chi2 / 2)),
            "p_exact": min(1.0, 2 * tail)}


def paired_bootstrap(n, a, b, n_resamples=10_000, seed=0, chunk=1_000):
    """Paired bootstrap over SENTENCES for the accuracy difference A - B.

    Syllables in one sentence are not independent (same article, same words, same errors), so we resample
    whole sentences with replacement, the same draw for both models, and recompute
        delta* = sum(a*) / sum(n*) - sum(b*) / sum(n*).
    For sentence exact match pass n = ones, a = exact_a, b = exact_b.

    Returns the observed delta, a 95% percentile interval, and a two-sided p-value: twice the share of
    resamples on the other side of zero from the observed delta (add-one smoothed so it is never 0).
    """
    n, a, b = (np.asarray(v, dtype=np.float64) for v in (n, a, b))
    rng = np.random.default_rng(seed)
    m = len(n)
    deltas = []
    for start in range(0, n_resamples, chunk):
        size = min(chunk, n_resamples - start)
        # how many times each sentence is drawn in each resample: same as m draws with replacement
        w = rng.multinomial(m, np.full(m, 1 / m), size=size).astype(np.float64)
        deltas.append((w @ a - w @ b) / (w @ n))
    deltas = np.concatenate(deltas)
    observed = float((a.sum() - b.sum()) / n.sum())
    if observed > 0:
        other_side = np.sum(deltas <= 0)
    elif observed < 0:
        other_side = np.sum(deltas >= 0)
    else:
        other_side = n_resamples
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    return {"delta": observed, "ci_low": float(lo), "ci_high": float(hi),
            "p": min(1.0, 2 * (other_side + 1) / (n_resamples + 1)), "n_resamples": n_resamples}


def compare(records, pred_a, pred_b, n_resamples=10_000, seed=0):
    """Both tests at two levels: per Hakka syllable (accuracy) and per sentence (exact match)."""
    pc = paired_correctness(records, pred_a, pred_b)
    return {
        "n_syllables": int(pc["n"].sum()), "n_sentences": len(pc["n"]),
        "acc_a": float(pc["a"].sum() / pc["n"].sum()), "acc_b": float(pc["b"].sum() / pc["n"].sum()),
        "exact_a": float(pc["exact_a"].mean()), "exact_b": float(pc["exact_b"].mean()),
        "syllable_mcnemar": mcnemar(pc["syl_a"], pc["syl_b"]),
        "syllable_bootstrap": paired_bootstrap(pc["n"], pc["a"], pc["b"], n_resamples, seed),
        "sentence_mcnemar": mcnemar(pc["exact_a"], pc["exact_b"]),
        "sentence_bootstrap": paired_bootstrap(np.ones_like(pc["n"]), pc["exact_a"], pc["exact_b"],
                                               n_resamples, seed),
    }


PREDICTIONS_FILE = "test_predictions.json"


def load_predictions(run_dir):
    return json.loads((Path(run_dir) / PREDICTIONS_FILE).read_text(encoding="utf-8"))


def format_comparison(name_a, name_b, result):
    sm, sb = result["syllable_mcnemar"], result["syllable_bootstrap"]
    em, eb = result["sentence_mcnemar"], result["sentence_bootstrap"]
    return "\n".join([
        f"{name_a} vs {name_b}: {result['n_syllables']:,} Hakka syllables in {result['n_sentences']:,} sentences",
        f"  syllable accuracy  {result['acc_a']:.2%} vs {result['acc_b']:.2%}  "
        f"delta {sb['delta']:+.2%} [95% CI {sb['ci_low']:+.2%}, {sb['ci_high']:+.2%}]  bootstrap p {sb['p']:.4f}",
        f"    McNemar: only {name_a} right {sm['only_a']:,}, only {name_b} right {sm['only_b']:,}, "
        f"exact p {sm['p_exact']:.2g} (chi2 {sm['chi2']:.2f}, p {sm['p_chi2']:.2g})",
        f"  sentence exact     {result['exact_a']:.2%} vs {result['exact_b']:.2%}  "
        f"delta {eb['delta']:+.2%} [95% CI {eb['ci_low']:+.2%}, {eb['ci_high']:+.2%}]  bootstrap p {eb['p']:.4f}",
        f"    McNemar: only {name_a} right {em['only_a']:,}, only {name_b} right {em['only_b']:,}, "
        f"exact p {em['p_exact']:.2g} (chi2 {em['chi2']:.2f}, p {em['p_chi2']:.2g})",
    ])


def main():
    parser = argparse.ArgumentParser(description="Paired significance tests between two runs' test predictions "
                                                 f"(each run directory needs {PREDICTIONS_FILE}).")
    parser.add_argument("run_a")
    parser.add_argument("run_b")
    parser.add_argument("--data", default="data/processed")
    parser.add_argument("--resamples", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    records = load_split(Path(args.data) / "test.jsonl")
    result = compare(records, load_predictions(args.run_a), load_predictions(args.run_b), args.resamples, args.seed)
    print(format_comparison(Path(args.run_a).name, Path(args.run_b).name, result))


if __name__ == "__main__":
    main()
