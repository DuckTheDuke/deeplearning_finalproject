# Hakka tone-mark restoration

Restoring Pha̍k-fa-sṳ tone marks in Hakka Wikipedia text with a BiLSTM-CRF whose CRF layer is written from scratch.
Final project for an upper-division deep learning course.

## Overview

Hakka written in Pha̍k-fa-sṳ (the church romanization) marks tone with diacritics, but text typed without them
is common and loses meaning. This project takes **toneless, lowercase syllables as input and predicts one tone
tag per syllable**, so the marks can be put back.

| tag | tone | share of train syllables |
|---|---|---|
| circumflex | 陰平 | 23.6% |
| grave | 陽平 | 18.4% |
| acute | 上聲 | 11.3% |
| vertical | 陽入 | 5.5% |
| none | 去聲 / 陰入 | 41.2% |
| X | foreign word, never scored | |

The task is hard because the same toneless syllable often carries different tones in different words, so a
lookup of the most common tone per syllable gets only 78.9%. Context matters: whole hyphen-joined words fix most
of that, and the rest depends on words the model has never seen.

![Tone ambiguity](figures/3_tone_ambiguity_summary.png)

## Results

Test set: 40,299 Hakka syllables from 943 held-out articles. "Unseen" means syllables inside words that never
appear in training (9.4% of test syllables). Neural rows are mean ± std over seeds 0, 1 and 2.

| model | all | seen words | unseen words | macro-F1 | sentence exact |
|---|---|---|---|---|---|
| syllable majority | 78.9% | 80.2% | 65.9% | 77.8% | 17.7% |
| word majority | 92.1% | 94.8% | 65.9% | 91.9% | 53.1% |
| linear CRF (sklearn-crfsuite) | 93.4% | 95.7% | 71.4% | 93.3% | 58.9% |
| BiLSTM-softmax | 93.18 ± 0.07% | 95.44 ± 0.10% | 71.30 ± 0.28% | 93.05 ± 0.06% | 59.71 ± 0.73% |
| **BiLSTM-CRF** | **93.39 ± 0.16%** | **95.61 ± 0.15%** | **71.90 ± 0.38%** | **93.29 ± 0.15%** | **60.15 ± 0.65%** |

What the experiments showed, against the predictions written down before training:

- **Exp 1, CRF vs softmax head.** Predicted: the CRF would be slightly better overall and clearly better on
  sentence exact match. Result: the CRF is ahead on average on every metric (93.39 vs 93.18 overall, 60.15 vs 59.71
  sentence exact), but the gap is small. Paired significance tests (McNemar and paired bootstrap) found it
  significant on seed 0 only (+0.47 points, 95% CI +0.28 to +0.66), not on seeds 1 and 2 (p = 0.31 and 0.52),
  so the evidence for a CRF advantage is weak.
- **Exp 2, seen vs unseen words.** Unseen words are much harder than seen ones, as predicted: 95.61% vs 71.90% for
  the CRF and 95.44% vs 71.30% for the softmax. On unseen words both beat the word-lookup baseline (65.9%) but
  only roughly tie the linear CRF (71.4%).
- **Exp 3, learning curve (10% and 30% of training articles).** Predicted: the CRF's advantage would grow with
  less data, because its transition matrix is a prior that needs few examples. **This prediction failed:** there
  was no CRF advantage at 10% (85.94 ± 0.14% vs 86.00 ± 0.24%) or 30% of the data (90.11 ± 0.12% vs
  90.16 ± 0.07%).
- Neither neural model clearly beats the linear CRF baseline (93.4%), which uses hand-made features. The BiLSTM
  also needs word-position features: without them the BiLSTM-CRF dropped to 91.75% in early tuning, so hyphen
  word boundaries carry much of the signal.

Full tables, per-tone F1 and significance results: [`docs/experiments.md`](docs/experiments.md),
[`docs/baselines.md`](docs/baselines.md), and [`docs/error_analysis.md`](docs/error_analysis.md).

## Model

Syllable embedding (128) + character CNN (64) + word-position embedding (16) + capitalization embedding (8)
→ 2-layer BiLSTM, 256 units per direction → 6 emission scores per syllable → CRF or softmax head.
2,967,318 parameters with the CRF head. The CRF itself has only 48: a 6×6 transition matrix, 6 start scores and
6 end scores.

Locked config, chosen on validation and never tuned on test: dropout 0.3, Adam lr 1e-3, batch 32, up to 40
epochs, early stopping with patience 5 on validation accuracy, gradient clipping at 5.

## Reproduce

Hardware used: one NVIDIA RTX 4070 (12 GB), 3 runs at a time. All 18 runs took under 1 GPU-hour in total
(57.8 minutes of summed run time in W&B; course budget: 20). The longest run, crf-seed0, took 8 min 1 s.

```bash
uv sync                    # Linux/Windows: torch 2.11.0+cu128 (NVIDIA driver >= 570); macOS: PyPI torch (MPS)
uv run python -c "import torch; print(torch.cuda.is_available())"

# 1. Data (gitignored). Download the Hakka dump, then build the splits.
uv run hf download wikimedia/wikipedia --repo-type dataset --include "20231101.hak/*" --local-dir data/
# move data/20231101.hak/train-00000-of-00001.parquet to data/hakwiki.parquet
uv run python -m hakka_tones.data          # -> data/processed/{train,val,test}.jsonl, docs/data_card.md

# 2. Baselines
uv run python -m hakka_tones.baselines     # -> docs/baselines.md

# 3. Experiments: 18 runs, 3 at a time. Rerun the same command to resume after a crash.
uv run python -m hakka_tones.experiments            # add --wandb to also log to Weights & Biases
uv run python -m hakka_tones.experiments --summarize   # -> docs/experiments.md, with significance tests

# 4. Diagnostics: gradient norms (from MLflow), CRF transitions, confusion matrix, error analysis
uv run python -m hakka_tones.diagnostics all        # -> figures/6-9, docs/error_analysis.md

# 5. Tests, including the CRF checked against pytorch-crf
uv run pytest -q
```

To train a single model: `uv run python -m hakka_tones.train --head crf --seed 0`. To compare two runs:
`uv run python -m hakka_tones.evaluate checkpoints/crf-seed0 checkpoints/softmax-seed0`.
Every run logs loss, per-component gradient norms and validation metrics to MLflow.

## Repo layout

| path | what it does |
|---|---|
| `src/hakka_tones/data.py` | cleans the dump, strips tones into tags, splits by article |
| `src/hakka_tones/evaluate.py` | shared metrics; McNemar and paired bootstrap tests |
| `src/hakka_tones/baselines.py` | syllable majority, word majority, linear CRF baselines |
| `src/hakka_tones/crf.py` | **linear-chain CRF written from scratch**: sequence score, forward algorithm (log partition), Viterbi decoding. Tested against `pytorch-crf` in `tests/test_crf.py` |
| `src/hakka_tones/loader.py` | vocabularies (from train only), dataset, length-bucketed batches |
| `src/hakka_tones/model.py` | the BiLSTM tagger with CRF or softmax head |
| `src/hakka_tones/train.py` | one training run with early stopping, MLflow and optional W&B logging |
| `src/hakka_tones/experiments.py` | runs all 18 experiment runs and writes the summary |
| `src/hakka_tones/diagnostics.py` | gradient-norm plot, CRF transition heatmap, confusion matrix, error analysis |
| `check_hakwiki.py`, `visualize_hakwiki.py` | data sanity checks and figures 1-5 |
| `tests/` | pytest suite |

## Figures

Learned CRF transition scores (which tone tends to follow which):

![CRF transitions](figures/7_crf_transitions.png)

Confusion matrix of the BiLSTM-CRF on the test set:

![Confusion matrix](figures/8_confusion_matrix.png)

Accuracy by how often a word appears in training:

![Accuracy by word frequency](figures/9_accuracy_by_word_frequency.png)

## AI Usage

AI was used throughout this project to help brainstorm and implement the model. It was also used to iron out any problems 
I had when running things. Its value can not be understated, as this project probably could not have been completed in 
a timely fashion without the use of it.

## Data and license

- **Source:** the Hakka Wikipedia dump from 2023-11-01 (`wikimedia/wikipedia`, config `20231101.hak`, on
  Hugging Face). 10,246 articles; after dropping duplicates and mostly-Chinese-character articles, 9,430 remain.
- **Split by article** (80/10/10, seed 0), so no article appears in two splits, and vocabularies are built from
  the training split only. Train: 18,443 sentences / 316,354 syllables; val: 2,243 / 38,824; test: 2,363 / 40,299.
- Details: [`docs/data_card.md`](docs/data_card.md). The data is not in the repo; the steps above rebuild it.
- Wikipedia text is licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The example
  sentences quoted in `docs/error_analysis.md` come from Hakka Wikipedia and are under CC BY-SA 4.0 too, as would
  be any processed splits or trained checkpoints derived from it.
- The code is released under the [MIT License](LICENSE).
