"""Diagnostics and error analysis for trained taggers: the plots and tables for the report.

  grads        per-component gradient norms from MLflow (logged by train.py every 50 steps, before clipping)
  transitions  the learned CRF transition / start / end scores as a heatmap, next to the training-data bigrams
  errors       per-tone confusion matrix, accuracy by how often a word was seen in training, the words that
               fail most, and unseen-word examples; writes docs/error_analysis.md
  all          all three

Examples (run names are train.py's: crf-seed0, softmax-frac0.1-seed2, ...):
  uv run python -m hakka_tones.diagnostics all
  uv run python -m hakka_tones.diagnostics grads --runs crf-seed0 softmax-seed0
  uv run python -m hakka_tones.diagnostics transitions --run crf-seed0
  uv run python -m hakka_tones.diagnostics errors --run crf-seed0 --compare softmax-seed0 --split test

Everything reads from checkpoints/<run>/ (model.pt, vocab.json, results.json, and the test_predictions.json
that train.py saves) and the MLflow store that train.py wrote to; nothing is retrained. Runs without saved
predictions (or --split val) are predicted again from the checkpoint.
"""
import argparse
import json
import logging
import random
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402

from hakka_tones.data import TAGS, TONE_MARKS, WORD  # noqa: E402
from hakka_tones.evaluate import PREDICTIONS_FILE, TONE_TAGS, train_word_set, word_keys  # noqa: E402
from hakka_tones.loader import TaggingDataset, load_splits, load_vocabs, make_loader  # noqa: E402
from hakka_tones.model import Tagger  # noqa: E402

MARK_OF = {"circumflex": "̂", "grave": "̀", "acute": "́", "vertical": "̍"}
CJK_FONTS = ["Arial Unicode MS", "PingFang TC", "Microsoft JhengHei", "Microsoft YaHei", "Noto Sans CJK TC"]
TAG_LABELS = {  # how each tag is written and its Hakka tone name (for tables)
    "circumflex": "â circumflex · 陰平", "grave": "à grave · 陽平", "acute": "á acute · 上聲",
    "vertical": "a̍ vertical · 陽入", "none": "a none · 去聲/陰入", "X": "X foreign",
}
SHORT = {t: t for t in TAGS}  # figure axes: plain names (DejaVu draws the a̍ mark badly)
FREQ_BINS = [(0, 0, "0 (unseen)"), (1, 1, "1"), (2, 4, "2–4"), (5, 19, "5–19"), (20, None, "20+")]

# Same reference palette as visualize_hakwiki.py: categorical slots in fixed order, recessive ink and grid.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008a17", "#6a4ce2", "#ec4647"]
SURFACE, INK, INK_2, GRID, NEUTRAL = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df", "#efefef"
SEQUENTIAL = LinearSegmentedColormap.from_list("blue", ["#f4f8fd", "#9dc8f7", "#338ced", "#1757ac", "#0e3d7e"])
DIVERGING = LinearSegmentedColormap.from_list("blue_red", ["#1757ac", "#84b9f3", NEUTRAL, "#f19a9a", "#b8282a"])
HEAD_COLOR = {"crf": SERIES[0], "softmax": SERIES[1]}

logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)  # no "findfont" noise for absent fonts
HAVE_CJK = bool({f.name for f in font_manager.fontManager.ttflist} & set(CJK_FONTS))


def figure_label(tag):
    """Axis label for a tone: with its Chinese name when a CJK font is installed, otherwise without."""
    name = TAG_LABELS[tag].split(" · ")
    return f"{tag} · {name[1]}" if HAVE_CJK and len(name) > 1 else tag


plt.rcParams.update({
    # DejaVu has the Latin tone marks; the CJK fonts cover the Chinese tone names on Mac / Windows / Linux.
    "font.family": ["DejaVu Sans", *CJK_FONTS],
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK_2, "text.color": INK,
    "xtick.color": INK_2, "ytick.color": INK_2, "axes.titlesize": 12, "axes.titleweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
})


def save(fig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"wrote {path}")
    return path


# ----------------------------------------------------------------------------------------------------------
# Gradient norms (MLflow)
# ----------------------------------------------------------------------------------------------------------

def gradient_histories(run_name, experiment="tagger", tracking_uri=None):
    """{component: (steps, norms)} for the most recent MLflow run with this name."""
    from mlflow.tracking import MlflowClient

    client = MlflowClient(tracking_uri)
    exp = client.get_experiment_by_name(experiment)
    if exp is None:
        raise SystemExit(f"no MLflow experiment {experiment!r} at {client.tracking_uri}")
    runs = client.search_runs([exp.experiment_id], filter_string=f"attributes.run_name = '{run_name}'",
                              order_by=["attributes.start_time DESC"], max_results=1)
    if not runs:
        raise SystemExit(f"no MLflow run named {run_name!r} in experiment {experiment!r}")
    run = runs[0]
    histories = {}
    for key in sorted(k for k in run.data.metrics if k.startswith("grad_norm/")):
        points = sorted(client.get_metric_history(run.info.run_id, key), key=lambda m: m.step)
        histories[key.split("/", 1)[1]] = (np.array([m.step for m in points]), np.array([m.value for m in points]))
    if not histories:
        raise SystemExit(f"run {run_name!r} has no grad_norm/* metrics")
    return histories


def total_norm(histories):
    """The global norm that clip_grad_norm_ compares to --clip: sqrt of the sum of squared component norms."""
    steps = next(iter(histories.values()))[0]
    return steps, np.sqrt(sum(norms ** 2 for _, norms in histories.values()))


def smooth(values, window):
    if window <= 1 or len(values) < window:
        return values
    kernel = np.ones(window) / window
    padded = np.concatenate([np.full(window - 1, values[0]), values])
    return np.convolve(padded, kernel, mode="valid")


COMPONENT_ORDER = ["syllable_embed", "char_cnn", "word_features", "lstm_l0", "lstm_l1", "emission", "crf"]


def plot_gradient_norms(histories_by_run, path, clip=5.0, window=5):
    """One panel per run, one line per component (log scale), plus the global norm and the clip threshold."""
    runs = list(histories_by_run)
    fig, axes = plt.subplots(1, len(runs), figsize=(6.2 * len(runs), 4.2), sharey=True, squeeze=False)
    components = [c for c in COMPONENT_ORDER if any(c in h for h in histories_by_run.values())]
    components += sorted({c for h in histories_by_run.values() for c in h} - set(components))
    for ax, run in zip(axes[0], runs):
        hist = histories_by_run[run]
        for i, comp in enumerate(components):
            if comp in hist:
                steps, norms = hist[comp]
                ax.plot(steps, smooth(norms, window), color=SERIES[i % len(SERIES)], lw=1.6, label=comp)
        steps, total = total_norm(hist)
        ax.plot(steps, smooth(total, window), color=INK, lw=1.2, ls="--", label="total (what is clipped)")
        ax.axhline(clip, color=INK_2, lw=0.8, ls=":")
        ax.text(1.0, clip, f"clip = {clip:g}", va="bottom", ha="right", color=INK_2, fontsize=8,
                transform=ax.get_yaxis_transform())
        ax.set_yscale("log")
        ax.set_title(run)
        ax.set_xlabel("training step")
    axes[0][0].set_ylabel("gradient L2 norm (before clipping)")
    handles = {}  # every component from every panel (the softmax panel has no crf line)
    for ax in axes[0]:
        for h, label in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(label, h)
    axes[0][-1].legend(handles.values(), handles.keys(), fontsize=8, frameon=False, loc="center left",
                       bbox_to_anchor=(1.01, 0.5))
    fig.suptitle(f"Per-component gradient norms ({window}-point moving average)", fontsize=12)
    return save(fig, path)


# ----------------------------------------------------------------------------------------------------------
# Checkpoints and predictions
# ----------------------------------------------------------------------------------------------------------

def tagger_from_state_dict(state, num_tags=len(TAGS)):
    """Rebuild a Tagger with the sizes stored in a checkpoint, so any configuration loads."""
    head = "crf" if "crf.transitions" in state else "softmax"
    layers = sum(1 for k in state if k.startswith("lstm.weight_hh_l") and not k.endswith("_reverse"))
    model = Tagger(state["syllable_embed.weight"].shape[0], state["char_cnn.embed.weight"].shape[0], num_tags,
                   head=head, syllable_dim=state["syllable_embed.weight"].shape[1],
                   char_dim=state["char_cnn.embed.weight"].shape[1], char_out=state["char_cnn.conv.weight"].shape[0],
                   word_pos_dim=state["word_pos_embed.weight"].shape[1], caps_dim=state["caps_embed.weight"].shape[1],
                   hidden=state["lstm.weight_hh_l0"].shape[1], layers=layers, dropout=0.0)
    model.load_state_dict(state)
    return model.eval()


def load_run(run_dir, device="cpu"):
    """(model, syllable vocab, char vocab, train.py args) from checkpoints/<run>/."""
    run_dir = Path(run_dir)
    if not (run_dir / "model.pt").exists():
        raise SystemExit(f"no checkpoint at {run_dir / 'model.pt'}: train the run first")
    state = torch.load(run_dir / "model.pt", map_location=device)
    syllable_vocab, char_vocab = load_vocabs(run_dir / "vocab.json")
    results = run_dir / "results.json"
    args = json.loads(results.read_text())["args"] if results.exists() else {}
    return tagger_from_state_dict(state).to(device), syllable_vocab, char_vocab, args


def predict(model, records, syllable_vocab, char_vocab, device="cpu", batch_size=64):
    """Predicted tag strings per sentence, in the order of `records`."""
    loader = make_loader(TaggingDataset(records, syllable_vocab, char_vocab), batch_size, shuffle=False)
    preds = [None] * len(records)
    model.eval()
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        for i, tag_ids in zip(batch["index"].tolist(), model.predict(batch)):
            preds[i] = [TAGS[t] for t in tag_ids]
    return preds


def run_predictions(run_dir, split, records, device="cpu"):
    """The run's predictions for a split: train.py's saved test predictions if they fit, else predict now."""
    saved = Path(run_dir) / PREDICTIONS_FILE
    if split == "test" and saved.exists():
        preds = json.loads(saved.read_text(encoding="utf-8"))
        if len(preds) == len(records) and all(len(p) == len(r["tags"]) for p, r in zip(preds, records)):
            return preds
        print(f"{saved} does not match the {split} data; predicting again")
    model, syllable_vocab, char_vocab, _ = load_run(run_dir, device)
    return predict(model, records, syllable_vocab, char_vocab, device)


# ----------------------------------------------------------------------------------------------------------
# CRF transitions
# ----------------------------------------------------------------------------------------------------------

def crf_scores(model):
    """(transitions K×K, start K, end K) as numpy arrays."""
    if model.crf is None:
        raise SystemExit("this checkpoint has a softmax head: there is no transition matrix to plot")
    crf = model.crf
    return (crf.transitions.detach().cpu().numpy(), crf.start.detach().cpu().numpy(),
            crf.end.detach().cpu().numpy())


def transition_grid(transitions, start, end):
    """(K+1)×(K+1) grid: rows = previous tag with START on top, columns = next tag with END on the right."""
    K = len(start)
    grid = np.full((K + 1, K + 1), np.nan)
    grid[0, :K] = start
    grid[1:, :K] = transitions
    grid[1:, K] = end
    return grid


def bigram_log_probs(records, smoothing=1.0):
    """Training-data log P(next tag | tag), with START / END rows and columns, on the same grid."""
    K = len(TAGS)
    idx = {t: i for i, t in enumerate(TAGS)}
    counts = np.zeros((K + 1, K + 1))
    for rec in records:
        prev = 0  # START row
        for tag in rec["tags"]:
            counts[prev, idx[tag]] += 1
            prev = idx[tag] + 1
        counts[prev, K] += 1  # END column
    counts[0, K] = np.nan
    counts = counts + smoothing
    probs = counts / np.nansum(counts, axis=1, keepdims=True)
    return np.log(probs)


def is_dark(rgba):
    """True when white text reads better than dark text on this cell color (relative luminance)."""
    r, g, b = (c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgba[:3])
    return 0.2126 * r + 0.7152 * g + 0.0722 * b < 0.3


def heatmap(ax, grid, rows, cols, cmap, norm=None, fmt="{:+.2f}", vmin=None, vmax=None):
    im = ax.imshow(np.ma.masked_invalid(grid), cmap=cmap, norm=norm, vmin=vmin, vmax=vmax)
    ax.set_xticks(range(len(cols)), cols, rotation=35, ha="right")
    ax.set_yticks(range(len(rows)), rows)
    ax.grid(False)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for (r, c), v in np.ndenumerate(grid):
        if np.isfinite(v):
            ax.text(c, r, fmt.format(v), ha="center", va="center", fontsize=8,
                    color="white" if is_dark(im.cmap(im.norm(v))) else INK)
    return im


def plot_transitions(transitions, start, end, path, train_records=None, title="crf"):
    rows = ["START"] + [SHORT[t] for t in TAGS]
    cols = [SHORT[t] for t in TAGS] + ["END"]
    grid = transition_grid(transitions, start, end)
    panels = 2 if train_records else 1
    fig, axes = plt.subplots(1, panels, figsize=(6.4 * panels, 5.6), squeeze=False)
    bound = np.nanmax(np.abs(grid))
    im = heatmap(axes[0][0], grid, rows, cols, DIVERGING, norm=TwoSlopeNorm(0.0, -bound, bound))
    axes[0][0].set_title(f"Learned CRF scores ({title})")
    axes[0][0].set_xlabel("next tag  (END column = end[i])")
    axes[0][0].set_ylabel("previous tag  (START row = start[j])")
    fig.colorbar(im, ax=axes[0][0], fraction=0.046, pad=0.04, label="score (added to the path score)")
    if train_records:
        logp = bigram_log_probs(train_records)
        im2 = heatmap(axes[0][1], logp, rows, cols, SEQUENTIAL.reversed(), fmt="{:.1f}")
        axes[0][1].set_title("Training data: log P(next tag | previous tag)")
        axes[0][1].set_xlabel("next tag")
        fig.colorbar(im2, ax=axes[0][1], fraction=0.046, pad=0.04, label="log probability")
    return save(fig, path)


# ----------------------------------------------------------------------------------------------------------
# Error analysis
# ----------------------------------------------------------------------------------------------------------

def confusion_matrix(records, preds):
    """Counts, rows = gold tone (X never scored), columns = predicted tag (a tone can be mistaken for X)."""
    cm = np.zeros((len(TONE_TAGS), len(TAGS)), dtype=int)
    for rec, pred in zip(records, preds):
        for gold, guess in zip(rec["tags"], pred):
            if gold != "X":
                cm[TONE_TAGS.index(gold), TAGS.index(guess)] += 1
    return cm


def plot_confusion(cm, path, title):
    shares = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    used = [j for j, t in enumerate(TAGS) if t != "X" or cm[:, j].any()]
    fig, ax = plt.subplots(figsize=(6.6, 5.2))
    im = heatmap(ax, shares[:, used], [figure_label(t) for t in TONE_TAGS], [SHORT[TAGS[j]] for j in used],
                 SEQUENTIAL, fmt="{:.1%}", vmin=0, vmax=1)
    for r in range(len(TONE_TAGS)):
        for c, j in enumerate(used):
            ax.text(c, r + 0.3, f"{cm[r, j]:,}", ha="center", va="center", fontsize=6.5,
                    color="white" if is_dark(im.cmap(im.norm(shares[r, j]))) else INK_2)
    ax.set_xlabel("predicted tag")
    ax.set_ylabel("gold tone  (rows sum to 100%)")
    ax.set_title(f"Tone confusion matrix ({title})")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, format=matplotlib.ticker.PercentFormatter(1.0))
    return save(fig, path)


def raw_syllables(rec):
    """The syllables as written in the original sentence (with tone marks), aligned with rec['syllables']."""
    if "raw" not in rec:
        return None
    raws = [r for word in WORD.findall(rec["raw"]) for r in filter(None, word.split("-"))]
    return raws if len(raws) == len(rec["syllables"]) else None


def _strip(nfd):
    return "".join(ch for ch in nfd if ch not in TONE_MARKS)


def mark_positions(records):
    """Where the tone mark goes in each toneless syllable, learned from the marked forms in the data.

    Returns {toneless lowercase NFD syllable: index in it after which the mark is inserted}.
    """
    votes = defaultdict(Counter)
    for rec in records:
        for raw in raw_syllables(rec) or []:
            nfd = unicodedata.normalize("NFD", raw)
            marks = [i for i, ch in enumerate(nfd) if ch in TONE_MARKS]
            if len(marks) == 1:
                votes[_strip(nfd).lower()][marks[0]] += 1  # index in the stripped string = insertion point
    return {syl: c.most_common(1)[0][0] for syl, c in votes.items()}


def _guess_position(base):
    """Fallback rule when a syllable never appears marked: a > o > e > the last of i/u/ṳ > a syllabic m/n."""
    lower = base.lower()
    for vowels in ("a", "o", "e"):
        if vowels in lower:
            return lower.index(vowels) + 1
    for i in range(len(lower) - 1, -1, -1):
        if lower[i] in "iu":
            return i + 1 + (i + 1 < len(lower) and lower[i + 1] == "̤")
    for i, ch in enumerate(lower):
        if ch in "mn":
            return i + 1
    return len(lower)


def with_tone(raw, tag, positions):
    """Rewrite a written syllable with a different tone, e.g. ('hok', 'vertical') -> 'ho̍k'."""
    if tag == "X":
        return raw
    base = _strip(unicodedata.normalize("NFD", raw))
    if tag == "none":
        return unicodedata.normalize("NFC", base)
    pos = positions.get(base.lower(), _guess_position(base))
    return unicodedata.normalize("NFC", base[:pos] + MARK_OF[tag] + base[pos:])


def word_spans(rec):
    """[(word key, [positions])] for the Hakka words of a sentence, in order."""
    spans, keys = {}, word_keys(rec)
    for i, (key, wid) in enumerate(zip(keys, rec["word_ids"])):
        if key:
            spans.setdefault(wid, (key, []))[1].append(i)
    return list(spans.values())


def word_occurrences(records, preds, positions=None):
    """One row per Hakka word token: key, whether every syllable is right, and gold / predicted forms."""
    positions = positions or {}
    rows = []
    for s, (rec, pred) in enumerate(zip(records, preds)):
        raws = raw_syllables(rec) or rec["syllables"]
        for key, idx in word_spans(rec):
            gold_tags, pred_tags = [rec["tags"][i] for i in idx], [pred[i] for i in idx]
            rows.append({
                "sentence": s, "key": key, "positions": idx, "correct": gold_tags == pred_tags,
                "syllables_wrong": sum(g != p for g, p in zip(gold_tags, pred_tags)),
                "gold": "-".join(with_tone(raws[i], t, positions) for i, t in zip(idx, gold_tags)),
                "pred": "-".join(with_tone(raws[i], t, positions) for i, t in zip(idx, pred_tags)),
            })
    return rows


def train_word_counts(train_records):
    """How many times each word (as a whole, not per syllable) occurs in the training data."""
    return Counter(key for rec in train_records for key, _ in word_spans(rec))


def accuracy_by_frequency(records, preds, train_counts):
    """Syllable accuracy grouped by how many times the syllable's word occurs in training -> {label: (acc, n)}."""
    right, total = Counter(), Counter()
    for rec, pred in zip(records, preds):
        for gold, guess, key in zip(rec["tags"], pred, word_keys(rec)):
            if gold == "X":
                continue
            n = train_counts.get(key, 0)
            label = next(lab for lo, hi, lab in FREQ_BINS if n >= lo and (hi is None or n <= hi))
            right[label] += gold == guess
            total[label] += 1
    return {lab: (right[lab] / total[lab], total[lab]) for _, _, lab in FREQ_BINS if total[lab]}


def plot_accuracy_by_frequency(by_run, path):
    """Grouped bars: one group per frequency bin, one bar per run."""
    labels = [lab for _, _, lab in FREQ_BINS if any(lab in r for r in by_run.values())]
    runs = list(by_run)
    width = 0.8 / len(runs)
    fig, ax = plt.subplots(figsize=(7.6, 4.0))
    lowest = 1.0
    for k, run in enumerate(runs):
        head = run.split("-")[0]
        color = HEAD_COLOR.get(head, SERIES[(k + 2) % len(SERIES)]) if len(runs) <= 2 else SERIES[k % len(SERIES)]
        xs = np.arange(len(labels)) + (k - (len(runs) - 1) / 2) * width
        accs = [by_run[run].get(lab, (np.nan, 0))[0] for lab in labels]
        lowest = min(lowest, np.nanmin(accs))
        ax.bar(xs, accs, width * 0.92, color=color, label=run)
        for x, a in zip(xs, accs):
            if np.isfinite(a):
                ax.text(x, a, f"{a:.1%}", ha="center", va="bottom", fontsize=7.5, color=INK_2)
    first = next(iter(by_run.values()))
    ax.set_xticks(range(len(labels)), [f"{lab}\n({first[lab][1]:,} syll.)" if lab in first else lab for lab in labels])
    ax.set_xlabel("times the word occurs in the training data")
    ax.set_ylabel("syllable accuracy")
    ax.set_ylim(max(0.0, np.floor(lowest * 20) / 20 - 0.05), 1.0)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, fontsize=9)
    ax.set_title("Accuracy by word frequency in training")
    return save(fig, path)


def failing_words(occurrences, train_counts, top=25, unseen_only=False):
    """Words ranked by how many of their occurrences have at least one wrong syllable."""
    by_key = defaultdict(list)
    for occ in occurrences:
        if not unseen_only or occ["key"] not in train_counts:
            by_key[occ["key"]].append(occ)
    rows = []
    for key, occs in by_key.items():
        wrong = [o for o in occs if not o["correct"]]
        if not wrong:
            continue
        (gold, pred), _ = Counter((o["gold"].lower(), o["pred"].lower()) for o in wrong).most_common(1)[0]
        rows.append({"key": key, "n": len(occs), "errors": len(wrong), "train_count": train_counts.get(key, 0),
                     "gold": gold, "pred": pred})
    rows.sort(key=lambda r: (-r["errors"], -r["n"], r["key"]))
    return rows[:top]


def unseen_examples(records, occurrences, train_counts, k=15, seed=0):
    """A reproducible random sample of sentences where an unseen word was tagged wrong."""
    wrong = [o for o in occurrences if not o["correct"] and o["key"] not in train_counts]
    random.Random(seed).shuffle(wrong)
    out, used = [], set()
    for occ in wrong:
        if occ["sentence"] in used:
            continue
        used.add(occ["sentence"])
        out.append({**occ, "raw": records[occ["sentence"]].get("raw", " ".join(records[occ["sentence"]]["syllables"]))})
        if len(out) == k:
            break
    return out


def error_report(run, split, records, preds, train_counts, path, compare=None):
    """Markdown: per-tone recall table, top failing words (all and unseen), unseen-word examples."""
    positions = mark_positions(records)
    occs = word_occurrences(records, preds, positions)
    cm = confusion_matrix(records, preds)
    n_unseen = sum(o["key"] not in train_counts for o in occs)
    lines = [f"# Error analysis: {run} on the {split} set", "",
             "Generated by `python -m hakka_tones.diagnostics errors`. Words are toneless hyphen-joined keys; "
             "a word counts as wrong when any of its syllables gets the wrong tone. Gold and predicted forms "
             "are written with the tone marks put back (for a syllable never seen with a mark, its position is "
             "guessed).", "",
             f"Word tokens: {len(occs):,}, of which {n_unseen:,} ({n_unseen / max(len(occs), 1):.1%}) are words "
             f"never seen in training. Word accuracy: {np.mean([o['correct'] for o in occs]):.2%} overall, "
             f"{np.mean([o['correct'] for o in occs if o['key'] not in train_counts] or [np.nan]):.2%} on unseen words.",
             "", "## Per-tone recall and most common confusion", "",
             "| gold tone | syllables | recall | most often mistaken for |", "|---|---|---|---|"]
    for r, tag in enumerate(TONE_TAGS):
        row = cm[r]
        if not row.sum():
            continue
        others = [(row[j], TAGS[j]) for j in range(len(TAGS)) if TAGS[j] != tag and row[j]]
        top = max(others) if others else None
        mistaken = f"{top[1]} ({top[0] / row.sum():.1%})" if top else "–"
        lines.append(f"| {TAG_LABELS[tag]} | {row.sum():,} | {row[TAGS.index(tag)] / row.sum():.1%} | {mistaken} |")
    for title, unseen_only in (("Words that fail most often", False), ("Unseen words that fail most often", True)):
        lines += ["", f"## {title}", "", "| word | occurrences | wrong | in training | most common error: gold | predicted |",
                  "|---|---|---|---|---|---|"]
        for w in failing_words(occs, train_counts, unseen_only=unseen_only):
            lines.append(f"| {w['key']} | {w['n']} | {w['errors']} | {w['train_count']} | {w['gold']} | {w['pred']} |")
    lines += ["", "## Unseen-word examples", "", "Random sample (seed 0) of sentences with a mistagged unseen word.", ""]
    for ex in unseen_examples(records, occs, train_counts):
        lines += [f"- **{ex['gold']}** predicted as **{ex['pred']}**  ", f"  {ex['raw']}"]
    if compare:
        lines += ["", "## Compared runs", "", "| run | " + " | ".join(lab for _, _, lab in FREQ_BINS) + " |",
                  "|---|" + "---|" * len(FREQ_BINS)]
        for name, acc in compare.items():
            lines.append(f"| {name} | " + " | ".join(f"{acc[lab][0]:.2%}" if lab in acc else "–"
                                                     for _, _, lab in FREQ_BINS) + " |")
        lines.append("")
        lines.append("Syllable accuracy by how often the word occurs in training (see the frequency figure).")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {path}")
    return path


# ----------------------------------------------------------------------------------------------------------
# Commands
# ----------------------------------------------------------------------------------------------------------

def records_for(args, run_args):
    splits = load_splits(args.data, run_args.get("seed", 0), run_args.get("train_fraction", 1.0))
    return splits["train"], splits[args.split]


def run_grads(args):
    histories = {run: gradient_histories(run, args.experiment, args.tracking_uri) for run in args.runs}
    plot_gradient_norms(histories, Path(args.figures) / "6_gradient_norms.png", clip=args.clip)


def run_transitions(args):
    model, _, _, run_args = load_run(Path(args.checkpoints) / args.run)
    train = None
    if Path(args.data, "train.jsonl").exists():
        train = load_splits(args.data, run_args.get("seed", 0), run_args.get("train_fraction", 1.0))["train"]
    plot_transitions(*crf_scores(model), Path(args.figures) / "7_crf_transitions.png", train, title=args.run)


def run_errors(args):
    device = args.device
    by_freq, main = {}, None
    for run in [args.run, *args.compare]:
        run_dir = Path(args.checkpoints) / run
        results = run_dir / "results.json"
        run_args = json.loads(results.read_text())["args"] if results.exists() else {}
        train, records = records_for(args, run_args)
        preds = run_predictions(run_dir, args.split, records, device)
        counts = train_word_counts(train)
        assert set(counts) == train_word_set(train)
        by_freq[run] = accuracy_by_frequency(records, preds, counts)
        if main is None:
            main = (records, preds, counts)
    records, preds, counts = main
    plot_confusion(confusion_matrix(records, preds), Path(args.figures) / "8_confusion_matrix.png",
                   f"{args.run}, {args.split}")
    plot_accuracy_by_frequency(by_freq, Path(args.figures) / "9_accuracy_by_word_frequency.png")
    error_report(args.run, args.split, records, preds, counts, Path(args.docs) / "error_analysis.md",
                 compare=by_freq if args.compare else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["grads", "transitions", "errors", "all"])
    parser.add_argument("--run", default="crf-seed0", help="checkpoint for transitions and errors")
    parser.add_argument("--compare", nargs="*", default=["softmax-seed0"],
                        help="more runs for the accuracy-by-frequency plot (pass nothing to skip)")
    parser.add_argument("--runs", nargs="+", default=["crf-seed0", "softmax-seed0"], help="MLflow runs for grads")
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--checkpoints", default="checkpoints")
    parser.add_argument("--data", default="data/processed")
    parser.add_argument("--figures", default="figures")
    parser.add_argument("--docs", default="docs")
    parser.add_argument("--experiment", default="tagger")
    parser.add_argument("--tracking-uri", default=None, help="MLflow store (default: MLflow's own default)")
    parser.add_argument("--clip", type=float, default=5.0)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.command in ("grads", "all"):
        run_grads(args)
    if args.command in ("transitions", "all"):
        run_transitions(args)
    if args.command in ("errors", "all"):
        run_errors(args)


if __name__ == "__main__":
    main()
