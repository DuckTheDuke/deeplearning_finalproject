# Hakka tone restoration — project notes for Claude

Final project for an upper-division deep learning course, **due December 7, 2026**. Solo student (CS + Chinese
Studies, Hakka heritage). Task: restore Pha̍k-fa-sṳ tone marks in Hakka Wikipedia text. Input is toneless
lowercase syllables; output is one tone tag per syllable, from a **from-scratch BiLSTM-CRF**.

## Course requirements the project must meet
1. A new mechanism built from scratch and checked against a library: `src/hakka_tones/crf.py` (the student
   wrote `score_sequence`, `log_partition`, `viterbi_decode`), tested against `pytorch-crf` in `tests/test_crf.py`.
2. The math explained (equations, parameter count, gradient flow). There is an oral quiz, so explanations
   should teach, not just state.
3. Real GPU training on real data. 4. A fair test with no leakage (split by article, vocab from train only).
5. Non-deep baselines plus at least 2 experiments with predictions stated beforehand.
6. Diagnostics with a course tool: per-component gradient norms and MLflow (W&B optional).
7. About 20 GPU-hours or less, runnable from the uv environment.

## Layout
- `src/hakka_tones/data.py` cleaning → `data/processed/{train,val,test}.jsonl`, `docs/data_card.md`
- `evaluate.py` metrics (acc all/seen/unseen/template/non-template, per-tone F1, macro-F1, sentence exact)
- `baselines.py` syllable majority, word majority, sklearn-crfsuite linear CRF → `docs/baselines.md`
- `crf.py` linear-chain CRF (48 params: 6×6 transitions + 6 start + 6 end)
- `loader.py` vocabs, dataset, length-bucketed batches; `model.py` Tagger; `train.py` one run
- `experiments.py` all 18 experiment runs + `docs/experiments.md` summary
- Tags: circumflex (陰平), grave (陽平), acute (上聲), vertical (陽入), none (去聲/陰入), X (foreign, never scored)

## Setup (any machine)
```
uv sync
# data (gitignored), then rebuild the splits; seed 0 gives the same split everywhere
uv run hf download wikimedia/wikipedia --repo-type dataset --include "20231101.hak/*" --local-dir data/
# move data/20231101.hak/train-00000-of-00001.parquet to data/hakwiki.parquet
uv run python -m hakka_tones.data
uv run pytest -q          # 72 tests
```
On Windows/Linux, uv installs torch 2.11.0+cu128 (needs NVIDIA driver ≥ 570); on macOS, torch from PyPI (MPS).
Check the GPU: `uv run python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"`.
Expected data sizes: train 18,443 sentences / 316,354 Hakka syllables; val 2,243; test 2,363 / 40,299.

## Locked config (chosen on validation, do not retune on test)
dropout 0.3, word dropout 0, Adam lr 1e-3, batch 32, max 40 epochs, early stopping patience 5 on val
acc_all, grad clip 5. These are the `train.py` defaults. Model: syllable emb 128 + char CNN 64 + word-position
emb 16 + caps emb 8 → 2-layer BiLSTM 256/direction → 6 emissions → CRF or softmax. 2,967,318 params with CRF.

## Experiments — next step: run them on the RTX 4070 PC
```
uv run python -m hakka_tones.experiments            # 18 runs, 3 at a time; rerun to resume/retry
uv run python -m hakka_tones.experiments --summarize
```
- **Exp 1** CRF vs softmax, full data, seeds 0-2. Prediction: CRF slightly better on all/unseen and clearly
  better on sentence exact match, because it scores whole tag sequences (tone sandhi-like patterns in words).
- **Exp 2** seen vs unseen words, from Exp 1 runs. Prediction: large gap (~95% vs ~71%); unseen words are
  where the neural model should beat the word-lookup baseline (65.9%).
- **Exp 3** learning curve at 10% and 30% of training articles, both heads, seeds 0-2. Prediction: the CRF's
  advantage is larger with less data (the transition matrix is a strong prior that needs few examples).
- Optional Exp 4: constrained decoding.
Run all 18 on the same machine. Mac results below are for reference only and are not in git.

## Results so far (Mac, seed 0, test set)
| model | all | seen | unseen | non-template | macro-F1 | exact |
|---|---|---|---|---|---|---|
| word majority baseline | 92.1% | 94.8% | 65.9% | 91.4% | 91.9% | 53.1% |
| linear CRF baseline | 93.4% | 95.7% | 71.4% | 92.8% | 93.3% | 58.9% |
| BiLSTM-CRF (30-epoch cap) | 93.37% | 95.61% | 71.65% | 92.76% | 93.29% | 60.26% |
| BiLSTM-softmax (hit 30 cap) | 93.02% | 95.33% | 70.69% | 92.39% | 92.91% | 59.08% |

Without word-position features the BiLSTM-CRF got only 91.75%: hyphen word boundaries matter.
Tuning on val (CRF): dropout 0.5 raised val unseen to 76.2% but lowered val all (93.21% vs 93.53%), and word
dropout 0.1 did not help, so the base config stayed. A Mac epoch took ~25-30 s; a run ~12 min.

## Still to do (by Dec 7)
1. Run the 18 experiments, then `--summarize` (mean ± std).
2. Significance test: paired bootstrap or McNemar on CRF vs softmax predictions (add to `evaluate.py`).
3. Diagnostics: gradient-norm plot from MLflow, CRF transition heatmap, optional saliency.
4. Error analysis (which tones/words fail, unseen-word examples).
5. Report and oral-quiz prep (CRF forward algorithm, Viterbi, NLL gradient = marginals − gold, param counts).

## Working rules
- Commit only when asked; **push only when the user explicitly says to push**.
- End commit messages with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- Never type API keys (W&B etc.); the user runs `wandb login` themselves.
- Don't share the user's personal details with external services.
- Pass shell arguments written out explicitly (an unquoted `$var` in zsh broke runs before).
