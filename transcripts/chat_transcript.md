# Chat transcript: Hakka tone restoration final project

Your messages and Claude's replies, in order. Tool calls, file contents and system notes are left out; the full raw log is in the exported zip.

---

### You · 2026-11-02 22:02 UTC

@"/Users/sunnycheung/Downloads/final-project-brainstorm.md"
read this and report back

---

### Claude · 2026-11-02 22:05 UTC

I read the brief and did it, rather than just summarizing it. My two picks are a Hakka idea and a video-game idea, so you get one of each interest and both project types (capability and efficiency).

## Step 1: Five ideas

| # | Title | Pitch | New mechanism | Dataset | Type | Risk |
|---|---|---|---|---|---|---|
| A | **Hakka speech recognizer** | Train a small speech model that turns Taiwanese Hakka audio into romanized text | **CTC loss** (forward–backward over alignments), built on LSTMs | [HAT corpus (NYCU)](https://sites.google.com/nycu.edu.tw/fsw/home/challenge-2023): ~80 h of speech, ~100 speakers | Capability | **High** (you must apply for access) |
| B | **Hakka tone-mark restoration** | Given romanized Hakka (Pha̍k-fa-sṳ) with the tone marks stripped, put them back | **CRF output layer** on a character BiLSTM | [Hakka Wikipedia dump](https://dumps.wikimedia.org/hakwiki/): ~10k articles (Nov 2023 figure) | Capability | Low–Med |
| C | **Tiny Steam-review classifier** | Shrink a DistilBERT teacher into a ~4M-param CNN that predicts whether a reviewer recommends the game | **Knowledge distillation** (temperature-softened KL loss) | [Steam Review Dataset 2017 (Zenodo)](https://zenodo.org/record/1000885): ~6.4M English reviews | Efficiency | Low |
| D | **Dota 2 draft win predictor** | Predict the match winner from the 10 heroes picked, modeling hero synergies and counters | **Factorization-machine pairwise layer** ("bi-interaction pooling") on hero embeddings | [UCI Dota2 Games Results](https://archive.ics.uci.edu/dataset/367/dota2+games+results): ~103k matches, 113 heroes (from memory, confirm) | Capability | Med |
| E | **Chess puzzle difficulty from a piece graph** | Predict a Lichess puzzle's rating with a graph network over which pieces attack or defend which | **Graph convolution (GCN)** | [Lichess puzzle DB](https://database.lichess.org/#puzzles): several million puzzles (confirm the current count) | Capability | Med |

None of these uses reinforcement learning, LLM pretraining or image generation, so nothing had to be scaled down.

---

## Step 2a: Idea B, Hakka tone-mark restoration (BiLSTM-CRF)

**Why it fits you:** it's directly about your heritage language, the data is free and needs no approval, it's cheap to run, and a CRF is small enough to derive fully for the oral quiz.

**Task:** Take the Pha̍k-fa-sṳ text, split letters from their accents with Unicode NFD, delete the accents to make the input, and keep them as the labels. Each character gets one tag: none, acute, grave, circumflex, macron, and so on. Count the real tag set in Week 1; expect around 6–10 tags.

**The math you'd explain**
- Emissions come from the BiLSTM: `E[t, j]` is how much character t looks like tag j. Transitions `A[i, j]` are learned scores for tag i followed by tag j.
- Score of a full tag sequence: `s(x, y) = Σ_t E[t, y_t] + Σ_t A[y_{t-1}, y_t]`, plus start and end scores.
- Normalizer by the forward algorithm: `α_t(j) = E[t, j] + logsumexp_i(α_{t-1}(i) + A[i, j])`, and `log Z = logsumexp_j α_T(j)`.
- Loss: `L = log Z − s(x, y_true)`.
- Gradients:
  - `∂L/∂E[t, j] = P(y_t = j | x) − 1[y_t = j]`: model belief minus truth, the same shape as softmax plus cross-entropy, but with marginals over whole sequences.
  - `∂L/∂A[i, j] =` expected count of the i→j transition minus the observed count.
  - Autograd computes all of this through the logsumexp; you should still be able to derive it by hand.
- Decoding uses Viterbi: the same recursion with max in place of logsumexp, plus backpointers.
- Check against the `pytorch-crf` library: same log-likelihood and the same Viterbi path on random inputs, to within about 1e-5.

**Rough parameter count** (character vocab ~60, embedding 64, 2-layer BiLSTM with 256 hidden units per direction, K ≈ 8 tags):

| Part | Params |
|---|---|
| Embedding | 60·64 ≈ 4k |
| LSTM layer 1 | 2 × [4·256·(64+256) + 8·256] ≈ 659k |
| LSTM layer 2 | 2 × [4·256·(512+256) + 8·256] ≈ 1.58M |
| Emission layer | 512·8 + 8 ≈ 4k |
| CRF (transitions + start/end) | 8² + 16 = 80 |
| **Total** | **≈ 2.24M** |

A good quiz point: the CRF adds only 80 parameters but changes the training objective completely.

**Dataset:** [dumps.wikimedia.org/hakwiki](https://dumps.wikimedia.org/hakwiki/). The last figure I found was about 10,153 articles in Nov 2023. **I don't know how many tone-marked syllables that gives.** Many articles are stubs or written in Chinese characters, so filtering is your first job in Week 1. If you end up with less than ~200k syllables, the deep-learning case gets weak (see the fallback).

**Non-deep baseline:** a lookup table that maps each toneless syllable to its most frequent toned form in the training set. Optionally add a bigram-context version. It's a strong baseline, which makes it a fair one.

**Experiments, each with its prediction stated first**
1. **CRF head vs. plain softmax head**, same BiLSTM. *Prediction:* the CRF gains little per character but more on whole-syllable accuracy, because it stops invalid accent combinations inside a syllable.
2. **Unidirectional vs. bidirectional LSTM.** *Prediction:* bidirectional wins mainly on *ambiguous* syllables (toneless forms that map to 2 or more toned forms). Report results on that subset separately.
3. **Learning curve at 10%, 30% and 100% of the data.** *Prediction:* the lookup baseline levels off early and the neural models keep improving. If they don't, the dataset is too small, which is an honest finding.

**Diagnostics:** per-layer gradient norms over training, focusing on long sentences (vanishing gradients). Also a heatmap of the learned transition matrix A, which should show linguistically sensible patterns.

**Compute:** under 2 GPU-hours in total. This would even run on the M3 Pro using MPS.

**Biggest risk:** the data is small or noisy. Tone marking may be inconsistent, and bot-generated template stubs could repeat the same sentences across articles. **That repetition would leak test sentences into training.**

**Fallback:**
- Split by article and remove near-duplicate sentences with n-gram hashing.
- If the data is still too thin, switch to *Mandarin* pinyin tone restoration (zh Wikipedia converted with `pypinyin`). The caveat is that the labels then come from a tool, not from humans, and you'd have to say so.

**Limitation / ethics:** Hakka tones differ by dialect (Sixian vs. Hailu, for example). A model trained on whatever dialect dominates Wikipedia would push one standard and erase the others. A small number of editors also wrote most of the corpus.

**Week-by-week (solo, so you own every part, which means the quiz covers all of it)**
- **W1:** Download and filter the dump, write the NFD labeling, dedupe, make the article-level split, and get data statistics. Build the lookup baseline.
- **W2:** Implement the CRF forward algorithm, Viterbi and loss from the equations, check them against `pytorch-crf`, and train the softmax version.
- **W3:** Run the three experiments, logged in MLflow, with gradient-norm hooks and the transition heatmap.
- **W4:** Error analysis on ambiguous syllables, then write the report: equations, parameter table and gradient derivation. Rehearse deriving `∂L/∂E` out loud.

---

## Step 2b: Idea C, distilling a Steam-review classifier

**Why it fits you:** it's about video games, it's the efficiency type, and the risk is low. The data is huge and the compute is predictable.

**Task:** predict thumbs up or down from the review text. The prediction targets come from the separate `review_score` field, not from the text itself.

**The math you'd explain**
- Softened probabilities: `p^T = softmax(z / T)` for both teacher logits `z_t` and student logits `z_s`.
- Loss: `L = α · CE(y, softmax(z_s)) + (1 − α) · T² · KL(p_t^T ‖ p_s^T)`.
- Gradient of the KD term with respect to a student logit: `T² · (1/T)(p_s^T − p_t^T) = T(p_s^T − p_t^T)`. The `T²` factor keeps the soft-target gradient on the same scale as the hard-label term when T changes. That's a classic quiz question.
- High T reveals "dark knowledge": how negative the teacher thinks a review is, not just which side it falls on.
- Check:
  - your KL against `F.kl_div(..., log_target=True)`
  - your hand-derived gradient against autograd
  - `torch.autograd.gradcheck` in float64

**Rough parameter count**
- Teacher: DistilBERT-base, ~66M parameters.
- Student: a TextCNN that reuses the teacher's tokenizer (30k vocab).
  - Embedding: 30k × 128 ≈ 3.84M
  - Convolution filters of width 3, 4 and 5 with 128 channels each: 128·128·(3+4+5) + 384 ≈ 197k
  - Output layer: 384·2 + 2
  - **Total ≈ 4.04M, about 16× smaller than the teacher.** Nearly all of it is the embedding table, which is worth pointing out in the report.

**Dataset:** [Zenodo: Steam Review Dataset (2017)](https://zenodo.org/record/1000885), described as over 6.4M English reviews in a ~2 GB CSV. Mirror if that link breaks: [HF rexarski/Steam_Reviews_980k](https://huggingface.co/datasets/rexarski/Steam_Reviews_980k).

**Non-deep baseline:** TF-IDF on word 1–2-grams with logistic regression. **Expect it to be strong (high 80s or better).** That doesn't break the project; it's the bar you're measuring against.

**Making the test fair**
- **Split by game:** test on games never seen in training, so the model can't memorize that a given title is loved.
- **Remove exact and near-duplicates across splits.** Steam has lots of copy-pasted reviews and ASCII art.
- The positive class is the large majority, so report **macro-F1**, not just accuracy.

**Experiments, each with its prediction stated first**
1. **Distilled student vs. the same student trained only on hard labels.** *Prediction:* KD gives a small gain on the full data and a bigger one when the student sees only 50k reviews.
2. **Temperature T ∈ {1, 2, 4, 8}.** *Prediction:* best at T ≈ 2–4. T = 1 adds little beyond hard labels, and T = 8 flattens the targets too much.
3. **Student size sweep (~0.5M, ~4M, ~15M).** *Prediction:* the gain from KD shrinks as the student grows. Plot macro-F1 against params, FLOPs and CPU latency at batch size 1, with the teacher and TF-IDF as reference points.

**Diagnostics:** gradient norms of the CE term vs. the KD term over training, to see which one drives learning. Also a CNN activation analysis: which n-grams fire most strongly per filter (for example "refund" or "early access").

**Compute (RTX 4070)**

| Step | GPU-hours |
|---|---|
| Fine-tune the teacher on ~1M reviews, fp16, max length 256 | ~2–3 |
| Compute teacher logits on the training set | ~0.5–1 |
| ~15 student runs | ~2–3 |
| **Total** | **≈ 6–8, well under 20** |

**Biggest risk:** the task turns out too easy and the student matches the teacher without any KD, so experiment 1 shows nothing.

**Fallback:** focus the claims on the small-data regime, the unseen-game split, and a harder subset (short reviews, or reviews with mixed sentiment). If KD still doesn't help, report the null result properly; it still counts as a full efficiency study.

**Limitation / ethics:**
- English only. That leaves out a large share of Steam reviewers, including many Chinese-language ones.
- The data includes review bombs, coordinated negative campaigns that are often political, so the labels sometimes reflect protest rather than game quality.
- Also note the scraping and terms-of-use status of the dataset.

**Week-by-week (solo)**
- **W1:** Download, clean, dedupe, split by game, run the TF-IDF baseline, and start the teacher fine-tune.
- **W2:** Implement the KD loss from the equations, check it numerically, compute teacher logits once, and build the TextCNN.
- **W3:** Experiments 1–3 in MLflow, plus latency and FLOPs measurement (`fvcore` or `thop`).
- **W4:** Diagnostics, error analysis, the efficiency plot and the report. Be ready to derive the `T²` factor on the spot.

---

## Step 3: Requirement check (strict)

✅ = passes · ⚠️ = borderline · ❌ = fails

| Req | A: Hakka speech (CTC) | B: Tone marks (CRF) | C: Steam KD | D: Dota draft (FM layer) | E: Chess puzzles (GCN) |
|---|---|---|---|---|---|
| 1. New mechanism | ✅ | ✅ | ✅ | ✅ (FMs aren't deep by themselves; the new piece is the pairwise layer inside a neural net) | ✅ |
| 2. From scratch + check | ✅ against `nn.CTCLoss` | ✅ against `pytorch-crf` | ✅ against `F.kl_div` + gradcheck | ⚠️ no standard library; check against a brute-force pairwise sum (`½[(Σv)² − Σv²]` identity) | ✅ against PyG `GCNConv` |
| 3. Explain the math | ✅ (forward–backward is heavy but doable) | ✅ | ✅ | ✅ | ✅ |
| 4. Real training | ✅ | ✅ | ✅ | ✅ | ✅ |
| 5. Real data, big enough | ⚠️ **you must apply under a non-commercial license**; access could take weeks. Distribution was by GitLab/email. I couldn't confirm whether Common Voice has Hakka as a backup | ⚠️ **number of usable syllables unknown**; many articles are stubs or in Chinese characters | ✅ millions of reviews | ✅ ~103k matches (confirm the size) | ✅ millions |
| 6. Fair test / no leakage | ✅ split by speaker | ⚠️ **template stubs repeat across articles** → split by article and dedupe | ⚠️ **TF-IDF may nearly solve it**; copy-paste reviews leak across splits → dedupe and split by game | ⚠️ not leaky, but the **ceiling is low** (draft-only models score roughly in the high 50s to ~60%, from memory, so verify), so gaps may sit inside the noise; you need confidence intervals | ⚠️ **leaky columns:** `Themes` (mateIn2, long, oneMove come from the solution), `Popularity`, `NbPlays`, `RatingDeviation` must all be dropped. Also apply the opponent's first move before building the graph |
| 7. Baseline + hypotheses | ⚠️ **no natural non-deep ASR baseline** without Kaldi in Docker; a nearest-neighbor transcript lookup is only a weak floor | ✅ frequency lookup | ✅ TF-IDF + LR | ✅ logistic regression | ✅ random forest on hand-built features |
| 8. Diagnostics | ✅ gradient norms + CTC alignment plots | ✅ | ✅ | ✅ hero-embedding synergy heatmap | ✅ |
| 9. Scope / compute | ⚠️ ~5–10 GPU-h fits, but the audio pipeline plus the access delay make 4 weeks tight | ✅ < 2 GPU-h | ✅ ~6–8 GPU-h | ✅ < 2 GPU-h | ✅ ~5 GPU-h if you subsample ~1M puzzles |
| Fit to interests | Hakka ★★★ | Hakka ★★★ | Games ★★ | Games ★★★ | ⚠️ chess is a game, but not a video game |

**Two notes**
- **Idea A** is the most exciting and the most personal. If you want it, email NYCU about HAT access **this week**, and keep B as your fallback since both are Hakka.
- **Idea D** is the strongest pure video-game option. The open question is whether the UCI data has timestamps or patch info. If it does, split by patch so you train only on past games.

Want me to expand A, D or E into the same full detail? I can also turn this into a shareable page if you want to send it to your instructor or TA.

**Sources:**
- [FSR Challenge 2023 – Hakka ASR (NYCU)](https://sites.google.com/nycu.edu.tw/fsw/home/challenge-2023)
- [HAT Phase I](https://sites.google.com/nycu.edu.tw/fsw/home/hat-phase-i)
- [Dialect-aware Hakka speech paper (arXiv 2602.22522)](https://arxiv.org/pdf/2602.22522)
- [HAT Dapu & Zhao'an, ROCLING 2025](https://aclanthology.org/anthology-files/pdf/rocling/2025.rocling-main.48.pdf)
- [Steam Review Dataset 2017 (Zenodo)](https://zenodo.org/record/1000885)
- [Steam_Reviews_980k (Hugging Face)](https://huggingface.co/datasets/rexarski/Steam_Reviews_980k)
- [Hakka Wikipedia stats (EverybodyWiki)](https://en.everybodywiki.com/Hakka_Wikipedia)

---

### You · 2026-11-02 22:10 UTC

can you expand on idea A

---

### Claude · 2026-11-02 22:12 UTC

# Idea A, expanded: a Hakka speech recognizer with a from-scratch CTC loss

**The project:** train a small speech model from scratch on the HAT corpus. It takes spoken Taiwanese Hakka and outputs Hakka Pinyin. The new mechanism is **CTC (Connectionist Temporal Classification)**, which you implement from its equations and check against `torch.nn.CTCLoss`.

**First, apply for HAT access this week.** You have to accept a non-commercial license. FSR-2023 handed out its data through GitLab and email, and I couldn't find a public download link. If access isn't confirmed by the end of Week 1, switch to the fallback below.

---

## Task and data

- **Dataset:** [HAT-Vol1](https://sites.google.com/nycu.edu.tw/fsw/home/challenge-2023) from NYCU and the Hakka Affairs Council. It has about 80 h of speech from about 100 speakers, split into training, evaluation and test sets. One 2026 paper built a dialect-labeled subset of 82.3 h covering Hailu, Sixian and Nan-Sixian ([arXiv 2602.22522](https://arxiv.org/pdf/2602.22522)). That suggests accent labels exist, but **confirm that per-utterance accent labels ship with the release.**
- **Size check:** 80 h at roughly 5 s per utterance is about 50–60k utterances, plenty for deep learning. This is my estimate; count the real number once you have the data.
- **Targets:** FSR-2023 had a Hakka-character track and a **Hakka Pinyin track**, scored by syllable error rate (SER). Use the Pinyin transcripts. Once you see them, check whether tones are written as digits or as marks.
- **What good looks like:** the FSR-2023 winners used large pretrained models and reached about **18% CER / 20% SER** on a mostly spontaneous evaluation set ([North system](https://arxiv.org/pdf/2310.03443), [ROCLING 2023](https://aclanthology.org/2023.rocling-1.46.pdf)). A ~7M-parameter model trained from scratch will do much worse. **My guess is 30–50% SER**, which is fine for a course project. Present those numbers as context, not as a direct comparison, since the test sets differ.
- **Hakka is not in Common Voice:** I found no Hakka there (and "Hakha Chin" is a different language). Don't count on it as a backup.

## Model and parameter count

80-band log-mel spectrogram → 2 conv layers (each halves time, so 4× total, giving 40 ms frames) → 3-layer BiLSTM → linear layer over Pinyin characters plus a **blank** token (V+1 ≈ 40).

| Part | Calculation | Params |
|---|---|---|
| Conv2d 1→32, 3×3 | 32·9 + 32 | 320 |
| Conv2d 32→32, 3×3 | 32·32·9 + 32 | 9.2k |
| Projection (32 ch × 20 freq = 640 → 320) | 640·320 + 320 | 205k |
| BiLSTM layer 1 (in 320, hidden 320) | 2 × [4·320·(320+320) + 8·320] | 1.64M |
| BiLSTM layers 2–3 (in 640) | 2 × 2 × [4·320·(640+320) + 8·320] | 4.93M |
| Output layer | 640·40 + 40 | 26k |
| **Total** | | **≈ 6.8M** |

**Quiz point:** the CTC loss has **no parameters**. It is purely a training objective.

## The math you'd explain

**1. The problem CTC solves.** There are ~300 audio frames but only ~30 output characters, and nobody labeled which frame belongs to which character. CTC sums over every possible alignment instead of needing one.

**2. The collapse function B.** Merge repeated tokens, then delete blanks: `h h _ a a _ k` → `hak`. A blank between repeats is what allows real double letters: `a _ a` → `aa`.

**3. Probability of a transcript.** `P(y|x) = Σ over all paths π with B(π) = y of Π_t p_t(π_t)`, where `p_t` is the softmax output at frame t.

**4. Forward algorithm.** Pad the label with blanks to get `l'` of length 2U+1. Then:

`α_t(s) = [α_{t-1}(s) + α_{t-1}(s-1) + α_{t-1}(s-2)·𝟙(l'_s ≠ blank and l'_s ≠ l'_{s-2})] · p_t(l'_s)`

Compute it in log space with logsumexp, because these products underflow. The loss is `L = −log(α_T(S) + α_T(S−1))`.

**5. Gradient.** With the matching backward pass β, the gradient with respect to the pre-softmax logit `u_t(k)` is:

`∂L/∂u_t(k) = p_t(k) − γ_t(k)`, where `γ_t(k) = (1/P(y|x)) · Σ_{s: l'_s = k} α_t(s)·β_t(s)`

γ is the "soft alignment": the posterior probability that frame t emits token k. This is the same "prediction minus expected target" shape as softmax plus cross-entropy, and as the CRF in Idea B.

**6. Feasibility constraint.** The number of frames after subsampling must be at least the label length plus the number of adjacent repeats. Otherwise P(y|x) = 0 and the loss is infinite. Experiment 2 tests this directly.

**Checking your implementation**
1. **Brute force:** with T = 4 frames and 3 tokens, enumerate every path and compare P(y|x) to your α recursion. This is a great thing to walk through in the quiz.
2. **Library check:** in float64 on random inputs, compare your loss and gradients to `nn.CTCLoss` to within about 1e-6.
3. **Speed:** a Python loop over T on the GPU is slow but workable (my estimate is roughly 5–10 extra minutes per epoch). Train the main model with your own loss. If the experiment sweeps run too slowly, switch them to `nn.CTCLoss` *after* you've shown the two match, and say so in the report.

**Decoding:** greedy (take the argmax at each frame, then apply B). Prefix beam search is a stretch goal.

## Non-deep baseline

Speech recognition has no "logistic regression" equivalent, so this is the part to plan carefully.

- **Recommended: a Kaldi GMM-HMM baseline in Docker.** This is the classic non-neural speech recognizer, and it's exactly the kind of non-Python tool that requirement 9's Docker clause allows for. Use a grapheme lexicon (each Pinyin syllable maps to its letters), so you don't need a hand-built pronunciation dictionary.
  - Timebox: about 3 days in Weeks 1–2.
  - Train a monophone model, then a triphone model.
- **If Kaldi takes too long:** use a nearest-neighbor floor instead. For each test utterance, find the closest training utterance by DTW (dynamic time warping) on MFCCs and output its transcript. It's weak, so tell your instructor which baseline you're using.

## Experiments (state each prediction before running it)

1. **Output units: Pinyin characters vs. whole toned syllables** (about 1–2k classes, built from the data). Score both by SER.
   - *Prediction:* characters win. With only 80 h, many syllable classes are rare (a long tail), while characters share statistics across syllables.
2. **Time subsampling: 2× vs. 4× vs. 8×.**
   - *Prediction:* 4× is best. At 8×, fast speech breaks the feasibility constraint, so you'll see infinite losses or dropped utterances, and accuracy falls. At 2×, training is slower with little gain. This experiment links directly to the math.
3. **Accent transfer: train on Sixian only vs. Sixian + Hailu, test on Hailu** (needs accent labels).
   - *Prediction:* the Sixian-only model degrades sharply on Hailu, and **tone errors grow more than base-syllable errors**, because the two accents use different tones.
   - Split every error into "base syllable wrong" vs. "only the tone wrong".

Report every result separately for read and spontaneous speech, if the metadata marks them. Make sure the splits are speaker-disjoint and confirm HAT's official splits are.

## Diagnostics (course tools)

- **Per-layer gradient norms** through the 3 BiLSTM layers and the convolutions, using hooks. Watch for vanishing gradients on long utterances.
- **CTC posteriogram:** a heatmap of the softmax output over time × tokens, saved at several epochs. Early in training it's almost all blank. The characteristic sharp spikes appear as the model learns alignment. This shows the γ term from the math in action.
- **Conv feature maps** on a spectrogram, to see which filters respond to tone contours vs. consonant bursts.

## Compute (RTX 4070)

| Step | Estimate |
|---|---|
| Log-mel features for 80 h (CPU, once) | ~30 min, no GPU |
| Main model, ~30 epochs | ~3–5 GPU-h |
| Ablations (~5 runs at ~15 epochs or on a 40 h subset) | ~8–10 GPU-h |
| Extra time from your own CTC loop | ~1–2 GPU-h |
| **Total** | **~13–18 GPU-h. Tight, but under 20** |

These are estimates. Time one epoch in Week 2 and adjust the ablations to fit. AWS is your overflow option.

## Biggest risk and fallback

**Risk:** data access, plus pipeline time. The license approval may take weeks, and audio processing eats time.

**Fallback ladder**
1. **No HAT data by the end of Week 1:** switch to **Idea B** (Hakka tone-mark restoration). It's still Hakka, and its schedule absorbs the lost week. The CTC code you've already written and checked on random tensors still goes in the report as extra work.
2. **To keep the speech project anyway:** run the same CTC pipeline on a public Common Voice language such as Taiwanese Mandarin or Cantonese. You'd lose the Hakka angle but keep the mechanism.
3. **Don't scrape Hakka TV or YouTube.** That raises copyright and consent problems, and you'd have no clean transcripts.

## Limitation / ethics to discuss

- **Accent coverage:** Vol1 covers mainly Sixian and Hailu. Dapu and Zhao'an were only added later. A system that works best for the dominant accents can speed up the decline of minority varieties, the opposite of what language revitalization needs.
- **Which Hakka:** HAT is *Taiwanese* Hakka. If your family's Hakka is a different variety (mainland, Southeast Asian or another), don't describe the model as "Hakka speech recognition" in general. This is a good personal point for the report.
- **License and consent:** non-commercial use only. Don't push the audio or the trained model to a public repo, and check whether the license lets you share the model weights.

## Week-by-week (solo)

| Week | Work |
|---|---|
| **Now** | Apply for HAT access. Write the CTC forward/backward on random tensors and pass the brute-force and `nn.CTCLoss` checks; none of this needs the data. |
| **1** | Data arrives: inspect the transcript format, build the tokenizer, extract log-mel features, filter out utterances that fail the feasibility constraint, check speaker splits. Start the Kaldi Docker baseline. **Decide by Friday whether to switch to Idea B.** |
| **2** | Model, training loop with MLflow, greedy decoder, CER/SER metrics. First full training run and timing. Finish the baseline. |
| **3** | Experiments 1–3, gradient-norm hooks, posteriogram snapshots. |
| **4** | Error analysis (tone vs. base-syllable errors, read vs. spontaneous), report, quiz prep. |

**Quiz prep:**
- Hand-compute α on a 3-frame example.
- Derive `p − γ`.
- Explain why blanks are needed between repeated letters.
- Explain why 8× subsampling breaks training.

## Requirement re-check (after this plan)

| Req | Status |
|---|---|
| 1–4, 8 | ✅ |
| 5. Real data | ⚠️ **depends on access** (the decision point is the end of Week 1) |
| 6. Fair test | ✅ if the splits are speaker-disjoint (verify) |
| 7. Baseline | ✅ with the Kaldi GMM-HMM; ⚠️ if you fall back to DTW nearest-neighbor |
| 9. Scope | ⚠️ **tight**: ~13–18 GPU-h plus the audio pipeline. Cut ablation epochs early if timing runs over. |

**Sources:**
- [FSR Challenge 2023 – Hakka ASR (NYCU)](https://sites.google.com/nycu.edu.tw/fsw/home/challenge-2023)
- [Dialect-aware Hakka speech modeling (arXiv 2602.22522)](https://arxiv.org/pdf/2602.22522)
- [The North System for FSR 2023 (arXiv 2310.03443)](https://arxiv.org/pdf/2310.03443)
- [ROCLING 2023 FSR student-group paper](https://aclanthology.org/2023.rocling-1.46.pdf)
- [HAT Dapu & Zhao'an, ROCLING 2025](https://aclanthology.org/anthology-files/pdf/rocling/2025.rocling-main.48.pdf)
- [Mozilla Common Voice early language list](https://www.bespacific.com/?p=68368)

---

### You · 2026-11-04 21:32 UTC

how do i apply for HAT access

---

### Claude · 2026-11-04 21:32 UTC

Released via ACLCLP. Let me check their licensing page.

You apply through **ACLCLP**, Taiwan's computational linguistics association, not NYCU. The official HAT page says the corpus is "Released via ACLCLP". The process is slower than I assumed: it uses **mailed paper forms**, and the requirements are written for Taiwan residents.

## The official process (from the [ACLCLP Chinese-language page](https://www.aclclp.org.tw/use_mat_c.php#hat))

HAT is only on the Chinese version of the page. The [English page](https://www.aclclp.org.tw/use_mat.php) lists other corpora but not HAT.

**1. Proof of identity**
- Individual applicants: a copy of your **身分證**, the Taiwan national ID card.
- Institutions: documents proving the organization's status.

**2. License agreement, signed, two copies**
- Individuals: [民眾使用授權書 (individual license, PDF)](https://www.aclclp.org.tw/doc/hat_agr_per_c.pdf)
- Organizations: [團體組織授權書 (institutional license, PDF)](https://www.aclclp.org.tw/doc/hat_agr_inst_c.pdf)
- Read the agreement before signing. The terms are in it.

**3. Fee: NT$1,000 per subset** (about US$30–35). Subsets include:
- 四縣腔 (Sixian, including Nan-Sixian) speech recognition data
- 海陸腔 (Hailu) speech recognition data
- Speech synthesis, media speech (~280 h of broadcast audio), and a Mandarin–Hakka parallel lexicon (~50k words), sold separately

For experiment 3 (accent transfer) you need **both** the Sixian and the Hailu recognition subsets, so NT$2,000.

**4. Mail everything** to:
社團法人中華民國計算語言學學會, 115022 台北市南港區舊莊街一段3巷34號1樓
(ACLCLP, 1F., No. 34, Ln. 3, Sec. 1, Jiuzhuang St., Nankang Dist., Taipei 115022, Taiwan)

**5. Payment:** postal transfer, cheque, or the [credit card form](https://www.aclclp.org.tw/doc/credit_e.pdf).

**Contact:** aclclp@aclclp.org.tw · +886-2-2788-1638

Separately, [speech.hakka.gov.tw](https://speech.hakka.gov.tw/) lets you search, play and download **samples**. That's useful for looking at the transcript format now, but it isn't enough data to train on.

## Problems for you

1. **The ID requirement.** The individual route asks for a Taiwan national ID. If you don't have one, you'll need the institutional route through your university, or an exception from ACLCLP.
2. **Timing.** Physical mail to Taipei, then processing, then delivery. With a 4-week project, I'd be surprised if the data arrived before Week 2, and it could take longer.

## What to do today

1. **Email ACLCLP before mailing anything.** Ask whether an international student can apply, whether scanned forms are accepted, and how long delivery takes. A draft is below.
2. **Ask your instructor** whether the university or your department can sign the institutional license. A department license is also cleaner for coursework.
3. **Stick to the Week 1 decision point.** If you don't have a clear "yes, data within ~1 week" by the end of Week 1, go with Idea B.

**Draft email.** It's in English, with a short Chinese version in case that gets a faster reply. I haven't sent anything.

> **Subject:** HAT corpus license inquiry — international student, coursework use / 臺灣客語語音資料庫授權申請詢問
>
> Dear ACLCLP,
>
> I'm an undergraduate at [University] in [country], and I'd like to license the 臺灣客語語音資料庫 (HAT) speech recognition data (四縣腔 and 海陸腔) for a non-commercial course project in deep learning.
>
> 1. As an international applicant without a Taiwan ID, can I apply as an individual (e.g., with a passport and a student ID), or should my university apply with the 團體組織授權書?
> 2. Can the signed agreement be submitted by scan or email, or must originals be mailed?
> 3. How is the data delivered, and roughly how long after the application?
>
> My project deadline is about four weeks away, so I'd be grateful for any guidance on the fastest route.
>
> 您好，我是[大學]的學生，希望申請HAT語音辨識語料（四縣腔、海陸腔）作為非商業的課程專題使用。請問外國學生是否可以個人身份申請（以護照及學生證代替身分證）？授權書是否可以電子方式寄送？以及大約多久可以收到資料？謝謝！
>
> Best regards,
> [Name]

Fill in the brackets and send it from your own account.

---

### You · 2026-11-04 21:36 UTC

Can you expand on plan B

---

### Claude · 2026-11-04 21:38 UTC

# Idea B, expanded: restoring Hakka tone marks with a BiLSTM-CRF

I checked the real data first, and it changes a few things from my earlier sketch.

## What the data actually looks like

- **Size today:** [Hakka Wikipedia's statistics page](https://hak.wikipedia.org/wiki/Special:Statistics) shows **10,511 articles** and **~660k words** in total.
- **Sample:** I pulled 40 random articles. 39 were written in **Pha̍k-fa-sṳ (PFS)**, and only 1 was in Chinese characters, which is good.
  - Text looks like: *"Kì chhai 1995-ngièn tet-to Nobel Fa-ho̍k-chióng…"*
- **Articles are short:** about 50 syllable tokens each, so the whole wiki is roughly **400–500k tokens.**
  - About 60% of tokens carry a tone mark.
  - The rest are either Hakka syllables whose tone is written with no mark, or foreign names ("Paramaribo", "Billy West").
- **Lots of templates.** Dates ("1943-ngièn 3-ngie̍t 19-ngit") and bot-made stubs ("X he Y ke yit-chak…") repeat everywhere. This drives the leak and triviality controls below.
- **Verdict:** small but usable, roughly 30–40k sentences, which is still "thousands of examples". It's not big, so the plan has to be about the *hard cases*, not overall accuracy.

## The task: tag each syllable with its tone mark

PFS has four tone marks plus "no mark" ([PFS orthography](https://en.wikipedia.org/wiki/Pha%CC%8Dk-fa-s%E1%B9%B3)):

| Tag | Mark | Example | Tone |
|---|---|---|---|
| 1 | circumflex `◌̂` (U+0302) | fâ | 陰平 (yin level) |
| 2 | grave `◌̀` (U+0300) | ngièn | 陽平 (yang level) |
| 3 | acute `◌́` (U+0301) | chióng | 上聲 (rising) |
| 4 | none | he, tet | 去聲 (departing) or 陰入 (yin entering) |
| 5 | vertical line `◌̍` (U+030D) | ngie̍t | 陽入 (yang entering) |
| X | n/a | Paramaribo | not Hakka; kept in the input, left out of the loss and the scores |

Six tags in total, so **K = 6**.

**Leak and preprocessing traps (important for requirement 6)**
- Apply Unicode NFD, then delete **only** U+0300, U+0301, U+0302 and U+030D.
  - **Don't strip every combining mark.** The `ṳ` vowel uses U+0324 (a diaeresis below), which is part of the letter, not a tone.
  - Add an assertion that no tone codepoints remain in the inputs.
- Labeling tokens as Hakka or X: build the set of valid Hakka syllables from all tone-marked training syllables, plus an initial+final pattern for unmarked ones. Anything that doesn't match gets X.
- **Split by article, never by sentence.** Remove exact-duplicate sentences after normalizing. Also flag "template" sentences, meaning ones whose skeleton (with numbers and names masked) appears 5 or more times. Report your scores on a **template-free test subset** as well as the full test set.
- Report results with and without the date tokens, since those are trivial to get right.

## Model and parameter count

Each syllable token is represented by a syllable embedding plus a small character CNN. The CNN lets the model handle rare syllables and also see the final -p/-t/-k, which signals an entering tone. That feeds a 2-layer BiLSTM, then an emission layer, then the CRF.

| Part | Calculation | Params |
|---|---|---|
| Syllable embedding (2k vocab × 128) | 2,000·128 | 256k |
| Character embedding (50 × 32) + CNN (width 3, 32→64) | 1.6k + 6.2k | 7.8k |
| BiLSTM layer 1 (in 192, hidden 256) | 2·[4·256·448 + 8·256] | 922k |
| BiLSTM layer 2 (in 512) | 2·[4·256·768 + 8·256] | 1.58M |
| Emission layer (512 → 6) | 512·6 + 6 | 3.1k |
| CRF (transitions + start/end) | 6² + 2·6 | **48** |
| **Total** | | **≈ 2.77M** |

## The math (for the report and the oral quiz)

- **Score:** `s(x, y) = Σ_t E[t, y_t] + Σ_t A[y_{t−1}, y_t] + start[y_1] + end[y_T]`
- **Forward algorithm:** `α_t(j) = E[t, j] + logsumexp_i(α_{t−1}(i) + A[i, j])`, and `log Z = logsumexp_j(α_T(j) + end[j])`.
- **Loss:** `L = log Z − s(x, y_true)`, averaged over sentences. Handle padding with a mask in the recursion.
- **Gradients:**
  - `∂L/∂E[t, j] = P(y_t = j | x) − 1[y_t = j]`
  - `∂L/∂A[i, j] = E[count of i→j] − observed count`
  - These marginals come from forward–backward. Autograd through logsumexp computes exactly this, so be able to show why.
- **Decoding:** Viterbi, the same recursion with max instead of logsumexp, plus backpointers.
- **Checks:**
  1. Brute force: with T = 4 and K = 3, enumerate all 81 tag sequences, compute Z directly, and compare to your α recursion.
  2. Library match: same NLL and the same Viterbi path as [`pytorch-crf`](https://github.com/kmkurn/pytorch-crf), within about 1e-6 in float64.
  3. Gradients: `torch.autograd.gradcheck` on your CRF layer.

**Quiz points to rehearse**
- Why a CRF and not independent softmaxes?
- Why does the CRF add only 48 parameters yet change the objective?
- What does a high `A[2, 2]` mean linguistically?

## Baselines (non-deep), from weakest to strongest

1. **Syllable majority:** each toneless syllable gets its most common tone in training.
2. **Word majority:** PFS joins the syllables of a word with hyphens (*Fa-ho̍k-chióng*), so look up the whole hyphenated word first and fall back to (1). **Expect this to be very strong on words seen in training.**
3. **Linear-chain CRF with handcrafted features**, using [`sklearn-crfsuite`](https://sklearn-crfsuite.readthedocs.io/): the syllable itself, its neighbors, its final consonant, and its position in the word. This is a non-deep CRF, so it separates what the CRF objective contributes from what the neural features contribute. That's a nice framing.

## Experiments (write each prediction down before running)

Use 3 random seeds for every neural run and report mean ± std. The differences will be small, so this matters.

1. **CRF head vs. softmax head**, same encoder.
   - *Prediction:* token accuracy improves by less than 0.5 points; whole-sentence exact match improves more.
   - If there's no gain, explain why: tone marks depend mostly on the syllable itself, so there's little left for tag-to-tag transitions to add. A null result with that explanation still counts.
2. **Words seen in training vs. unseen words.** Split the test tokens by whether their hyphenated word appears in training.
   - *Prediction:* the word-lookup baseline scores near the top on seen words but drops sharply on unseen ones. **The neural model's advantage is almost entirely on unseen words.** This is your main result.
3. **Learning curve at 10%, 30% and 100% of training articles.**
   - *Prediction:* the lookup baselines level off early; the BiLSTM-CRF keeps improving on unseen words.
4. *(Optional)* **Constrained decoding:** forbid the vertical-line tag on open syllables and forbid circumflex, grave and acute on syllables ending in -p/-t/-k.
   - *Prediction:* this only removes a handful of impossible outputs. A cheap rule matching what the model already learned is a finding worth reporting.

## Diagnostics

- **Gradient norms per layer** (embedding, CNN, both LSTM layers, emissions, CRF), using hooks logged to MLflow. Check whether the CRF transition gradients become tiny once the emissions are confident.
- **Heatmap of the transition matrix A,** with interpretation. Does it capture tone patterns in compounds?
- **Saliency:** the gradient of the chosen tag's score with respect to each input embedding. It shows which neighboring syllables the model uses. Compare seen and unseen words.

## Compute

About 500k tokens is tiny. One epoch takes seconds to a minute on the 4070, and it also runs on the M3 Pro using MPS. **All the experiments with 3 seeds fit in under 2 GPU-hours.** That leaves plenty of slack for mistakes.

## Risks and fallbacks

| Risk | Fallback |
|---|---|
| Too easy: word lookup scores ~95%+ overall | Make **unseen-word accuracy** and the template-free test set your headline numbers (experiment 2). Overall accuracy goes in the report as context only. |
| Not enough data after filtering (< 200k Hakka tokens) | Possible extra text: the 1924 Hakka New Testament and an [1898 romanized Bible-stories book](https://mioe.openmuseum.tw/muse/digi_object/0e5bdb77264b9d4742c3947484dce01f) in PFS. **Their copyright status is unconfirmed, and I couldn't confirm a clean digital text exists.** The modern [Today's Taiwan Hakka Version](https://en.wikipedia.org/wiki/Hakka_Bible:_Today%27s_Taiwan_Hakka_Version) Bible has a romanized edition, but it's almost certainly under copyright. Only use any of these after checking. |
| Inconsistent tone marking across editors | Measure the disagreement rate: how often the same word appears with different marks. Report it as the noise ceiling. |

## Limitations and ethics

- **Which dialect's tones?** PFS comes from 19th-century missionary work, and Hakka Wikipedia's tones follow one variety's citation tones. Sixian and Hailu have different tones, and spoken Hakka changes tones in context (tone sandhi), which the writing doesn't show. The model learns one written standard, not "Hakka".
- **Who wrote the data:** the wiki has 27 active users and 16 bots, so a few editors and bot templates dominate it.
- **Different spelling systems:** Taiwan's Ministry of Education uses a different romanization (臺灣客家語拼音方案). Your model serves only PFS readers and writers.
- **Personal connection:** your family's Hakka may use different tones from the wiki's, which is worth a sentence in the report.

## Week-by-week (solo; you'll be quizzed on all of it)

| Week | Work | Done when |
|---|---|---|
| **1** | Set up the uv project. Download `hakwiki-latest-pages-articles.xml.bz2` from [dumps.wikimedia.org/hakwiki](https://dumps.wikimedia.org/hakwiki/) and parse it (`mwparserfromhell`). Do the NFD stripping with assertions, Hakka-vs-X labeling, article split, dedupe and template flags. Report data statistics. Build baselines 1–3. | You have a data card with token counts, the share of unseen words in test, and baseline scores |
| **2** | Implement the CRF from the equations (forward, NLL, Viterbi), pass the brute-force, `pytorch-crf` and gradcheck tests. Build the encoder, train with a softmax head first, then the CRF. | Your CRF matches the library; the first model beats the syllable-majority baseline |
| **3** | Experiments 1–3 (and optionally 4) with 3 seeds each in MLflow. Gradient-norm hooks, A heatmap, saliency. | All results tables filled in |
| **4** | Error analysis: confusion matrix by tone, and seen vs. unseen words. Write the report: equations, parameter table, gradient derivation, ethics. Quiz drill: derive `∂L/∂E` and run Viterbi by hand on 3 tokens. | Report submitted; you can explain every line of `crf.py` |

## Requirement check (updated with the real data)

| Req | Status |
|---|---|
| 1. New mechanism (CRF) | ✅ |
| 2. From scratch + check | ✅ brute force + `pytorch-crf` + gradcheck |
| 3. Math | ✅ |
| 4. Real GPU training | ✅ (tiny, but real) |
| 5. Data size | ⚠️ **~400–500k tokens / ~30–40k sentences.** Enough, but small; confirm the count in Week 1 |
| 6. Fair test | ⚠️ → ✅ **if** you split by article, dedupe, keep the template-free test set, and assert the tone marks are stripped |
| 7. Baselines + hypotheses | ✅ three baselines, including a strong one |
| 8. Diagnostics | ✅ |
| 9. Scope | ✅ under 2 GPU-hours, pure Python, no Docker needed |

**Sources:**
- [Hakka Wikipedia statistics](https://hak.wikipedia.org/wiki/Special:Statistics)
- [Hakka Wikipedia dumps](https://dumps.wikimedia.org/hakwiki/)
- [Pha̍k-fa-sṳ (Wikipedia)](https://en.wikipedia.org/wiki/Pha%CC%8Dk-fa-s%E1%B9%B3)
- [Hakka Bible: Today's Taiwan Hakka Version](https://en.wikipedia.org/wiki/Hakka_Bible:_Today%27s_Taiwan_Hakka_Version)
- [1898 romanized Hakka Bible stories (NMTH)](https://mioe.openmuseum.tw/muse/digi_object/0e5bdb77264b9d4742c3947484dce01f)
- [MoE Minnan and Hakka dictionaries (Pleco forum)](https://www.plecoforums.com/goto/post?id=37981)

---

### You · 2026-11-04 22:06 UTC

<!-- reply 1 -->
> mwparserfromhell

what does this mean

---

### Claude · 2026-11-04 22:07 UTC

`mwparserfromhell` is a **Python library for reading Wikipedia's raw markup**. The name means "MediaWiki parser from hell", a joke about how messy that markup is.

### Why you'd need it

The Wikipedia dump doesn't contain clean text. It contains **wikitext**, the markup editors type, which looks like this:

```
'''Mario Molina''' ({{lang|en|Mario Molina}}, 1943-ngièn 3-ngie̍t 19-ngit) he [[Me̍t-sî-kô]] ke fa-ho̍k-kâ.<ref>...</ref>
[[Category:Fa-ho̍k-kâ]]
```

You only want the sentence. You don't want the bold markers (`'''`), the templates (`{{...}}`), the link brackets (`[[...]]`), the references or the categories. `mwparserfromhell` handles that:

```python
import mwparserfromhell

wikicode = mwparserfromhell.parse(raw_wikitext)
text = wikicode.strip_code()   # removes links, templates, bold, etc.
# → "Mario Molina (1943-ngièn 3-ngie̍t 19-ngit) he Me̍t-sî-kô ke fa-ho̍k-kâ."
```

You'd read the dump file article by article, run `strip_code()` on each one, and get plain Pha̍k-fa-sṳ text to split into sentences.

### Easier options

1. **Hugging Face's pre-cleaned Wikipedia.** The [`wikimedia/wikipedia`](https://huggingface.co/datasets/wikimedia/wikipedia) dataset has already stripped the markup, with one config per language. I believe it includes Hakka (a config like `20231101.hak`), but I haven't checked, so look at the dataset page first. If it's there, loading it takes one line:
   ```python
   from datasets import load_dataset
   ds = load_dataset("wikimedia/wikipedia", "20231101.hak")
   ```
   The catch is that it's a snapshot (Nov 2023, ~10.1k articles vs. ~10.5k today), which is fine for your project.
2. **WikiExtractor**: a command-line tool that converts a whole dump to plain text in one go.

I'd try the Hugging Face option first, since it saves you a day of Week 1. Use `mwparserfromhell` only if Hakka isn't there or the text looks badly cleaned. Either way, still run the leak checks: strip only the four tone marks, keep `ṳ`, and split by article.

---

### You · 2026-11-04 22:15 UTC

how do i check where the hakka data is on this hugging face data set

---

### Claude · 2026-11-04 22:15 UTC

I checked, and the Hakka data is there. It's a config called **`20231101.hak`**: one Parquet file of about 1.9 MB, located at `20231101.hak/train-00000-of-00001.parquet`. That's small because it's plain text, roughly 10k short articles.

## How to check it yourself

**Option 1: the website**
1. Go to [huggingface.co/datasets/wikimedia/wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia).
2. Open the **"Files and versions"** tab. You'll see 325 folders, one per language and date.
3. Scroll to, or use the browser's find for, `20231101.hak`. Inside is the Parquet file.

You can also use the **dataset viewer** on the main page: pick `20231101.hak` from the subset dropdown and scroll through the articles in your browser without downloading anything.

**Option 2: Python**

```python
from datasets import get_dataset_config_names, load_dataset

configs = get_dataset_config_names("wikimedia/wikipedia")
print([c for c in configs if "hak" in c])        # → ['20231101.hak']

ds = load_dataset("wikimedia/wikipedia", "20231101.hak", split="train")
print(ds)                                        # number of rows + columns (id, url, title, text)
print(ds[0]["title"], ds[0]["text"][:300])       # look at one article
```

Run it inside your uv environment after installing the library:

```bash
uv add datasets
```

**What to check in Week 1:**
- The row count, which should be around 10k.
- Whether the `text` column still has tone marks like `ngièn` and `ngie̍t`.
- That no wiki markup (`[[`, `{{`) is left over.

If all three look right, you can skip `mwparserfromhell` completely.

---

### You · 2026-11-04 22:17 UTC

I have the file how do i check it

---

### Claude · 2026-11-04 22:18 UTC

I found your file in Downloads, wrote a checking script, [check_hakwiki.py](check_hakwiki.py), and ran it. **The data is usable**, and it matches the estimate from my sample.

## What the check found

| Check | Result | Meaning |
|---|---|---|
| Articles | **10,246** (none empty) | As expected for the Nov 2023 snapshot |
| Article length | median 209 characters | Very short, mostly stubs |
| Script | 413 articles are mostly Chinese characters | **Drop these.** The rest is Pha̍k-fa-sṳ |
| Syllables | **~571k**, with **327k (57%) tone-marked** | Enough for the project |
| Tone marks | circumflex 127k · grave 103k · acute 64k · vertical line 34k | All four marks are there, in a sensible ratio. Your classes are imbalanced, so report per-tone accuracy |
| `ṳ` (U+0324) | 42k | Common, so keeping it when you strip tones really matters |
| Leftover markup | `[[` in 11 articles, `'''` in 7 | Almost clean. Skip `mwparserfromhell` and just drop or clean those ~20 articles |
| Repeated text | 5,742 of 26k "sentences" are duplicates | **The leak risk I warned about.** See below |

## What the duplicates are

The most-repeated items aren't real sentences. They're **section headings and footers** that appear on hundreds of articles, for example:
- "Li̍t-sṳ́ / Thi-lî / Hì-hèu / …" (History / Geography / Climate…), about 200 times
- "Nobel Vu̍t-lî-ho̍k Chióng tet-chióng ngìn" (Nobel physics laureate), 204 times

Add these cleaning steps to Week 1:
1. Split each article on newlines and **drop short lines with no sentence punctuation**. These are headings.
2. Remove sentences that appear more than a few times, or at least make sure every copy ends up in the same split.
3. Split train and test **by article**, as planned.

**Note:** the script's sentence splitter is rough, so treat "26k sentences" as approximate. Your real cleaning code will produce an exact count.

## To run it again yourself

```bash
python3 check_hakwiki.py ~/Downloads/train-00000-of-00001.parquet
```

It needs `pandas` and `pyarrow`. Your Anaconda Python already has both. In your uv project, run `uv add pandas pyarrow` first.

If you want to keep this work, I can move this session to a folder you choose.

---

### You · 2026-11-09 21:39 UTC

How much compute do you think this project needs

---

### Claude · 2026-11-09 21:39 UTC

**Very little: about 2–4 GPU-hours for the whole project, which is around a tenth of your 20-hour budget.** The RTX 4070 is more than enough, the M3 Pro would also work, and you don't need AWS.

## Why it's so small

- **Data:** about 571k syllables in total, so roughly 450k training tokens per epoch after the split.
- **Model:** about 2.8M parameters, and only about 2.5M of those do real computation. The embedding table is just a lookup.
- **Compute per epoch:** roughly 3 × 2 × 2.5M FLOPs per token, or about 15 MFLOPs, for the forward and backward passes. That's about **7 TFLOPs per epoch**. The 4070 does about 29 TFLOPS in fp32 at peak, and LSTMs reach only a small fraction of that. Even so, it's seconds of pure compute.
- **The real bottleneck is your own CRF code.** The forward algorithm loops over the sentence in Python, which is up to about 100 steps per batch. Expect **roughly 10–30 s per epoch**, so **5–15 minutes per 30-epoch run.**
- **Memory:** well under 1 GB of VRAM.

## Number of training runs

| What | Runs | Notes |
|---|---|---|
| Exp. 1: CRF vs. softmax head × 3 seeds | 6 | |
| Exp. 2: seen vs. unseen words | 0 | Reuses the Exp. 1 models; it's only a different way of scoring the test set |
| Exp. 3: learning curve (10%, 30%) × 2 heads × 3 seeds | 12 | The 100% runs come from Exp. 1 |
| Exp. 4: constrained decoding | 0 | Changes only decoding, so no retraining |
| Debugging, tuning, false starts | ~10–15 | Budget for this; it's always more than planned |
| **Total** | **~30–35 runs** | **~3–6 h of wall time at worst, ~2–4 GPU-h realistically** |

The small-data runs in Exp. 3 are much faster, which is why the realistic figure is below the worst case.

## Everything else runs on the CPU

- Baselines 1–2 (lookup tables): seconds.
- `sklearn-crfsuite` baseline: a few minutes.
- Brute-force and gradcheck tests for the CRF: seconds.
- Data cleaning: under a minute.

## How to keep it fast

- **Vectorize the CRF across the batch** and loop only over time steps, never over sentences.
- **Group sentences of similar length into a batch**, so short sentences don't carry long runs of padding.
- **Time one epoch in Week 2** and multiply by your run count. If the total comes out over ~10 hours, something is slow in your code; it isn't a sign you need more hardware.

So compute is not the risk for this project. The real risks are the small dataset and how easy the task may turn out to be. The spare budget means you can afford 3 seeds per experiment, and you should, since the differences you're measuring will be small.

---

### You · 2026-11-09 21:42 UTC

can you move this to a new project

---

### Claude · 2026-11-09 21:42 UTC

This session will move to **`~/GitHub/deeplearning_finalproject`** when this turn ends. The app will copy [check_hakwiki.py](check_hakwiki.py) there for you and tell me what it copied.

The Parquet file is staying in your Downloads folder, so the command to rerun the check doesn't change:

```bash
python3 check_hakwiki.py ~/Downloads/train-00000-of-00001.parquet
```

Once it's there, I can set up the project for Week 1: a uv environment, a `data/` folder, and a cleaning script for the steps the check showed are needed.

---

### You · 2026-11-09 21:42 UTC

can you set up the uv environemnt

---

### Claude · 2026-11-09 21:43 UTC

uv is installed and the project is set up. Next I'm adding PyTorch and the other libraries.

The uv environment is set up and working on your Mac.

**What I did:**
- **Installed uv** with Homebrew (version 0.13.7).
- **Created a Python 3.12 project** called `hakka-tones`, with a `src/hakka_tones/` folder for your code (the CRF, model and data modules will go there later).
- **Added the libraries:**
  - PyTorch
  - numpy, pandas, pyarrow
  - Hugging Face `datasets`
  - scikit-learn and `sklearn-crfsuite` (for the non-deep CRF baseline)
  - `pytorch-crf` (the library you'll check your own CRF against)
  - MLflow, matplotlib, tqdm
  - For development: pytest and ipykernel, so notebooks work
- **Set up two GPU setups in [pyproject.toml](pyproject.toml):** the Mac gets the normal PyTorch build that uses the M3 Pro's GPU (MPS). Your Windows or Linux PC with the 4070 gets the CUDA 12.8 build instead.
- **Added [.gitignore](.gitignore)** so the `.venv`, data files, MLflow runs and checkpoints stay out of git, and wrote a short setup section in [README.md](README.md).

**What I checked:** PyTorch 2.15 imports, MPS is available, and a matrix multiply runs on the Apple GPU. All the libraries import. [check_hakwiki.py](check_hakwiki.py) gives the same results as before when run through `uv run`.

**Not tested:** the 4070 machine. Its CUDA build is PyTorch 2.11, an older version than the Mac's 2.15, because that's the newest one in the CUDA 12.8 download index. That's fine for this project. On that machine, clone the repo, run the commands below, and confirm the second one prints `True`:

```bash
uv sync
```

```bash
uv run python -c "import torch; print(torch.cuda.is_available())"
```

From now on, run everything with `uv run python …` so it uses this environment, not Anaconda.

---

### You · 2026-11-09 21:47 UTC

Commit the working tree changes with a sensible message.

---

### Claude · 2026-11-09 21:47 UTC

I committed everything to `main` as **`bb66028`**: "Set up uv project for Hakka tone-mark restoration". It's the first commit in the repository.

It contains `pyproject.toml`, `uv.lock`, `.python-version`, `.gitignore`, `README.md`, `check_hakwiki.py` and `src/hakka_tones/__init__.py`. Nothing is uncommitted, and I haven't pushed anything.

---

### You · 2026-11-09 21:52 UTC

how can i visualize the data from wikipedia

---

### Claude · 2026-11-09 21:53 UTC

The five figures are drawn. I'm fixing two problems I noticed in them before showing you.

I wrote [visualize_hakwiki.py](visualize_hakwiki.py), which saves five charts to `figures/`. It's a plain static script, so you can reuse the PNGs in your report. To regenerate them:

```bash
uv run python visualize_hakwiki.py ~/Downloads/train-00000-of-00001.parquet
```

## What the charts show

1. **How often each tone mark appears.** About 426k Hakka syllables in total. "No mark" is the largest class at 43%, and the vertical-line (陽入) tone is rare at 6%. The classes are imbalanced, so report per-tone accuracy, not just overall accuracy.
2. **Tone split for the 25 most common syllables.** This is the core of your task in one picture.
   - Some syllables always take the same tone: *ke*, *he*, *koet*, *hok*, *ngien*. Lookup gets these right for free.
   - Others are truly ambiguous: *sṳ*, *thung*, *yi*, *vi*, *yen* each take three or four tones, so the model needs context to decide.
3. **How ambiguous are tones overall?** Only **44% of tokens** have one dominant tone. The other **56%** take two or more tones, where each tone counts only if it covers at least 5% of that syllable's uses. That means the task isn't trivial, which is good news for requirement 6.
4. **Article lengths.** The median is only **28 syllables**, so the wiki is mostly stubs.
5. **Most repeated lines.** Section headings like *Li̍t-sṳ́* (history, in about 3,500 articles) and *Thi-lî* (geography). These are the lines to remove in your cleaning step.

## Caveats

- **The "no mark" count is approximate.** It uses a rough filter: tokens of 1–6 letters, all lowercase, count as Hakka. A few foreign words probably still get through, so treat the 43% as an estimate.
- **The vertical-line mark (U+030D) sometimes shows as a dot** in the chart labels, for example in *va̍k* and *chhu̍k*. That's a matplotlib font-rendering limit; the data itself is correct.
- **I fixed one misleading chart before sending.** My first version of chart 3 counted a tone even if it appeared only once. That made 51% of tokens look like they had four tones, when most of it was stray typos.

To browse the raw articles without code, use the dataset viewer on the [Hugging Face page](https://huggingface.co/datasets/wikimedia/wikipedia) and choose the `20231101.hak` subset.

---

### You · 2026-11-09 21:56 UTC

Commit the working tree changes with a sensible message.

---

### Claude · 2026-11-09 21:57 UTC

I committed the changes to `main` as **`6ac5dc9`**: "Add Hakka Wikipedia data visualizations". It contains `visualize_hakwiki.py` and the five PNGs in `figures/` (about 424 KB), so they're ready to use in your report.

I left out `.DS_Store`, a hidden file macOS creates in folders, so it's still untracked. If you want, I can add it to `.gitignore` so it stops showing up. Nothing has been pushed.

---

### You · 2026-11-09 21:57 UTC

can you add it to gitignore and push

---

### Claude · 2026-11-09 21:57 UTC

`.DS_Store` is now in `.gitignore`, committed as `b002e6c`. I pushed `main` to [DuckTheDuke/deeplearning_finalproject](https://github.com/DuckTheDuke/deeplearning_finalproject) with all three commits: the uv setup, the visualizations and the ignore rule.

The remote didn't have a `main` branch yet, so this push created it, and your local `main` now tracks `origin/main`. Nothing is left uncommitted.

---

### You · 2026-11-09 21:59 UTC

how can i access the data myself

---

### Claude · 2026-11-09 21:59 UTC

The file is at `~/Downloads/train-00000-of-00001.parquet`. Here are four ways to look at it, from quickest to most flexible.

## 1. Browse it in a web page (no code)
Open the [dataset viewer on Hugging Face](https://huggingface.co/datasets/wikimedia/wikipedia/viewer/20231101.hak), which shows the `20231101.hak` subset. You can scroll and search the articles in your browser. It's the same data as your file.

## 2. A Jupyter notebook (best for exploring)
Your uv environment already includes `ipykernel`. Start Jupyter from the project folder:

```bash
uv run --with jupyter jupyter lab
```

Then in a notebook cell:

```python
import pandas as pd

df = pd.read_parquet("~/Downloads/train-00000-of-00001.parquet")
df.head()                                                   # first 5 articles: id, url, title, text
print(df.loc[0, "text"])                                    # read one full article
df[df["title"].str.contains("Hak", case=False)]             # search titles
df[df["text"].str.contains("ngie̍t")].shape                 # how many articles contain a word
```

**VS Code alternative:** open a `.ipynb` file and pick the kernel at `.venv/bin/python` in the project folder.

## 3. A quick look from the terminal

```bash
uv run python -c "import pandas as pd; df = pd.read_parquet('$HOME/Downloads/train-00000-of-00001.parquet'); print(df.sample(3)[['title','text']].to_string())"
```

## 4. Read the articles as plain text
Export everything to a `.txt` file you can open in any editor and search with Cmd+F:

```bash
uv run python -c "import pandas as pd; df = pd.read_parquet('$HOME/Downloads/train-00000-of-00001.parquet'); open('hakwiki.txt','w').write('\n\n'.join('# '+t+'\n'+x for t,x in zip(df.title, df.text)))"
```

## Keep the file with the project
I suggest moving it into the project's `data/` folder so your scripts don't depend on Downloads:

```bash
mkdir -p ~/GitHub/deeplearning_finalproject/data && mv ~/Downloads/train-00000-of-00001.parquet ~/GitHub/deeplearning_finalproject/data/hakwiki.parquet
```

`data/` is in `.gitignore`, so the file **won't be pushed to GitHub**. On your 4070 PC you'll need to download it again from inside the project folder:

```bash
uv run hf download wikimedia/wikipedia --repo-type dataset --include "20231101.hak/*" --local-dir data/
```

That command saves the file at `data/20231101.hak/train-00000-of-00001.parquet`; rename it to `data/hakwiki.parquet` so the path matches the Mac. The `hf` command comes from `huggingface_hub`, which the `datasets` library installs. If you move the file, I can update the scripts to read `data/hakwiki.parquet` by default.

---

### You · 2026-11-09 22:01 UTC

<bash-input>uv run python -c "import pandas as pd; df = pd.read_parquet('$HOME/Downloads/train-00000-of-00001.parquet'); open('hakwiki.txt','w').write('\n\n'.join('# '+t+'\n'+x for t,x in zip(df.title, df.text)))"</bash-input><bash-stdout>[No output was captured. The command ran in the terminal pane (tab 1); if it should have printed something, use read_terminal with tab_id "1" to check.]</bash-stdout><bash-stderr></bash-stderr>

---

### Claude · 2026-11-09 22:02 UTC

The export worked. [hakwiki.txt](hakwiki.txt) is 3.6 MB and has all 10,246 articles, each starting with a `# Title` line. Open it in any editor and use Cmd+F to search for words like `ngie̍t` or a title.

**The first article is junk.** *Thèu-Ya̍p* (頭頁) is Hakka Wikipedia's front page, and the export kept only leftover `‹ ›` navigation arrows and blank space. Add it to your Week 1 cleaning list: drop that page, plus any article that has almost no Hakka syllables.

The `.txt` file is in the project folder but isn't covered by `.gitignore`. It's generated from the data and you can recreate it any time, so it shouldn't go to GitHub.

---

### You · 2026-11-09 22:06 UTC

Yes, ignore it

---

### Claude · 2026-11-09 22:06 UTC

I added `hakwiki.txt` to `.gitignore` in the data section, so git no longer lists it as a new file. The only change left is `.gitignore` itself, which isn't committed or pushed yet.

---

### You · 2026-11-09 22:07 UTC

what should i watch out for when cleaning up the data

---

### Claude · 2026-11-09 22:08 UTC

I scanned the file for problems. These are the ones that actually show up in this data, in the order you'd handle them.

## 1. Unicode handling (where hidden bugs come from)
- **The file uses composed characters (NFC).** For example, `ṳ` is stored as a single character, U+1E73. Your pipeline should:
  1. convert to NFD (separate letters from marks),
  2. delete only the 4 tone marks,
  3. **convert back to NFC**, so `ṳ` becomes one character again and your vocabulary doesn't get split versions.
- **Don't strip every combining mark.** Besides U+0324 (the dots under `ṳ`, about 42k times), foreign names carry macrons, tildes, horns, breves and more, a few hundred each. Strip only U+0300, U+0301, U+0302 and U+030D, and add an assertion that none remain afterward.
- **Hangul gets mangled.** NFD splits Korean syllables into individual letters, which is why the scan turned up a few thousand Korean letter fragments. Treat any non-Latin script as X, not Hakka.
- **Cyrillic letters (`а` ×301)** look identical to Latin ones. Those tokens also have to be X.

## 2. Telling Hakka syllables from foreign words
- **Foreign names use the same marks as Hakka tones:** *Frédéric*, *Pyrénées*, *Québec*, Vietnamese *Cầu Giấy*. If they go through as Hakka, they become mislabeled training data.
- **Clues:**
  - 201 tokens have two or more marks; no real Hakka syllable has more than one, so all of these are foreign.
  - Hakka puts tone marks on a, e, i, o, u and ṳ (and occasionally on n or m), never on y.
- **Best approach:** build a **Hakka syllable list** (allowed initial consonants plus finals) and mark anything not on it as X. Don't rely on length or casing. This is how my plotting script went wrong (next point).

## 3. Capitalization ⚠️ (a bug in my plotting script)
**82k of the 327k tone-marked syllables are capitalized:** sentence starts, place names, terms like *Li̍t-sṳ́*. My plotting script assumed real Hakka syllables are all lowercase, so it **skipped all of them**. The charts' totals and percentages are therefore off. Lowercase the input and *store* the capitalization separately as a feature or for putting it back later. Don't use casing to decide what's Hakka.

## 4. Tone mark placement varies, but the tone doesn't
*ngìn-khiéu* (4,573 times) vs. *ngìn-khieú* (7 times): **same tone, mark on a different vowel.** Label tones **per syllable**, not per character, so this variation doesn't matter.

## 5. Real inconsistencies (your noise ceiling)
Of the 1,165 multi-syllable words used 20 or more times, **389 have more than one spelling.** Almost all of those are rare typos, such as *li̍t-sṳ́* 3,801 times vs. *li̍t-sṳ̂* 10. Measure the overall disagreement rate and report it as the best accuracy any model could reach. **Don't "fix" the labels with the majority spelling.** That would make the data look like your lookup baseline and inflate its score.

## 6. Leftover junk and template text
- **1,256 empty `()`** where a template (probably Chinese characters or pronunciation) was removed. Delete them.
- **The *Thèu-Ya̍p* front page** and its `‹ ›` arrows. Drop it.
- **Section headings** (*Li̍t-sṳ́*, *Thi-lî*… in thousands of articles): drop lines that have no sentence punctuation.
- **11,423 number+syllable tokens like `1943-ngièn`:** split the number off. These date syllables are trivially easy, so report scores with and without them.

## 7. Punctuation in two styles
The text mixes ASCII and full-width Chinese punctuation (`，` ×4,353, `。` ×2,442, `、`, `（）`, `《》`). Your sentence splitter must handle both `.` and `。`.

## 8. Duplicates and near-empty articles
- **171 articles are exact copies** of another article's text. Dedupe them **before** splitting into train and test.
- **702 articles are under 60 characters.** Decide on a minimum length and drop them.
- **413 articles are mostly Chinese characters.** Drop them.

## 9. Split order (to avoid leaks)
1. Clean.
2. Dedupe articles.
3. Split **by article** into train, validation and test.
4. *Then* build the syllable vocabulary, baseline lookup tables and template statistics from **training data only**.

## 10. Check each step
Write the cleaning as small functions with a `pytest` test for each tricky case: `ṳ` survives, `Frédéric` becomes X, `Li̍t-sṳ́` gets the right tags, the date gets split. These tests are also good preparation for the oral quiz.

---

### You · 2026-11-09 22:09 UTC

Yes, fix it

---

### Claude · 2026-11-09 22:10 UTC

The bug is fixed. The charts now include capitalized syllables, which adds **123k syllables that were missing before (544k total, up from 421k).**

## What changed in [visualize_hakwiki.py](visualize_hakwiki.py)
The filter now lowercases each token before checking it, and decides whether something is Hakka by spelling rules instead of casing:
- **Only Pha̍k-fa-sṳ letters:** no b, d, j, q, r, w, x or z, and `g` only as part of `ng`.
- **At most one tone mark,** and only on a vowel (`ṳ` included) or a syllabic m/n.
- **At most 6 letters.**

I tested it on sample words:
- **Kept as Hakka:** *Li̍t, sṳ́, Ngie̍t, chhùng, ńg*
- **Rejected as foreign:** *Frédéric, Québec, Cầu, Paramaribo, Abruzzo, Nobel, Weinberg*

My first version had two bugs, both caught by this test: it rejected `ng` (as in *ngìn*) and `ṳ́`. Both are fixed.

## How the numbers moved
| | Before | After |
|---|---|---|
| Hakka syllables | 421k | **544k** |
| "No mark" share | 43% | **40%** |
| Syllables with one dominant tone | 44% | **41%** |
| Median article length | 28 | **42 syllables** |

The overall picture is the same: about **59% of syllables take two or more tones**, so the task isn't trivial. The counts are just more accurate now.

**Still a rough filter.** Some short foreign words that happen to follow the spelling rules, like *Molise* or *the*, still count as Hakka. Your real cleaning code should check against a list of known Hakka syllables built from the training data.

I also moved the "median 42" label in the article-length chart so it no longer overlaps the tallest bar.

---

### You · 2026-11-09 22:11 UTC

Commit and push

---

### Claude · 2026-11-09 22:11 UTC

I committed the changes as **`efb3836`**: "Count capitalized Hakka syllables in data charts". It's pushed to [DuckTheDuke/deeplearning_finalproject](https://github.com/DuckTheDuke/deeplearning_finalproject) on `main`.

The commit has three things:
- the plotting-script fix
- the four regenerated charts
- the `.gitignore` rule for `hakwiki.txt`

Nothing is left uncommitted.

---

### You · 2026-11-11 21:25 UTC

alright what should i do next in regards to making the deep learning model

---

### Claude · 2026-11-11 21:25 UTC

The model is only as good as the data it's trained on, so **don't write the model first.** Build the pipeline in this order: each step gives the next one what it needs, and most of them are things you'll be quizzed on.

## Order of work

**1. A cleaning module that produces the final splits.** This is where you are now.
`src/hakka_tones/data.py` turns the Parquet file into `train/val/test.jsonl`. Each line is one sentence, stored as `{"article_id", "syllables": [...], "tags": [...]}`. It should cover everything from the cleaning checklist:
- NFD → strip only the 4 tone marks → NFC
- lowercase the syllables, keeping the capitalization as a separate field
- tag non-Hakka tokens as X
- remove the junk: empty `()`, headings, the front page, Chinese-character articles, duplicates
- split sentences on both `.` and `。`
- split numbers off tokens like `1943-ngièn`
- split **by article**, roughly 80/10/10, with a fixed random seed

Add `tests/test_data.py` with the tricky cases (`ṳ` survives, *Frédéric* becomes X, *Li̍t-sṳ́* gets the right tags). Then write a short data card listing the counts and the share of unseen words in the test set.

**2. Baselines.** These are quick, and they set the bar the model has to beat.
`baselines.py`: syllable-majority lookup, then word-majority lookup with fallback, then `sklearn-crfsuite` with handcrafted features. Score each one overall, per tone, and on **seen vs. unseen words**. If the lookups already reach ~97%, you know before training anything that your main result has to come from the unseen-word subset.

**3. The CRF from scratch.** This is the core of the project and the part you'll be quizzed on most.
`src/hakka_tones/crf.py` with `forward_algorithm` (log Z), `score_sequence`, `neg_log_likelihood` and `viterbi_decode`. All of them work on batches and handle padding with a mask. Then `tests/test_crf.py`:
- **brute force:** T = 4, K = 3, enumerate all 81 tag sequences and compare to your log Z
- **library match:** same log-likelihood and Viterbi path as `torchcrf.CRF`, within 1e-6 in float64
- **gradients:** `torch.autograd.gradcheck` passes

Write this one yourself, from the equations. Treat what I write as a reference to check against, not as your submission, because you have to defend every line out loud.

**4. Vocabulary and data loading.**
- Build the syllable vocabulary and character vocabulary from **training data only**.
- Write a `Dataset` that returns syllable IDs, character IDs, tags and a mask, plus a `collate_fn` that pads each batch.
- Group sentences of similar length into a batch so short sentences don't carry long runs of padding.

**5. The model.**
`model.py`: syllable embedding + character CNN → 2-layer BiLSTM → emission layer → either a softmax head or your CRF, switched by one flag. That flag is experiment 1. Print the parameter count and check it against the ~2.77M table from the plan.

**6. Training loop and first run.**
`train.py`: log the loss, validation accuracy and per-layer gradient norms to MLflow, and keep the best checkpoint. Use `torch.device("mps")` on the Mac or `"cuda"` on the 4070. **Time one epoch**, then multiply by your run count to check the budget. First goal: beat the syllable-majority baseline.

**7. Experiments and diagnostics.** Week 3, as planned: CRF vs. softmax, seen vs. unseen words, the learning curve, 3 seeds each, the transition-matrix heatmap and saliency.

## This week's milestones
- **End of this week:** steps 1–2 done. You have clean splits, baseline numbers and a data card.
- **Next week:** steps 3–6 done. The CRF passes all three tests and one full training run completes.

Steps 3–6 can be developed on random tensors while step 1 is still in progress, which helps if you're short on time.

Want me to build step 1, the cleaning module and its tests, here?

---

### You · 2026-11-11 21:26 UTC

yes

---

### Claude · 2026-11-11 21:28 UTC

The cleaning module is written. Next I'm writing its tests and then running it on the real data.

The cleaning is fixed and the splits are rebuilt: 395k Hakka syllables, up from 375k. I'm doing one last check of random sentences.

Step 1 is done: the cleaning module builds clean train/val/test splits plus a data card, and all 23 tests pass.

## What's new
- **[src/hakka_tones/data.py](src/hakka_tones/data.py):** the cleaning pipeline. Run it with:
  ```bash
  uv run python -m hakka_tones.data
  ```
  It reads `data/hakwiki.parquet` and writes `data/processed/{train,val,test}.jsonl` in about 2 seconds. I moved the Parquet file from Downloads into `data/`. Both are ignored by git.
- **[tests/test_data.py](tests/test_data.py):** 23 tests, all passing. They check that `ṳ` survives, that *Frédéric* and *Cầu* become X, that *Li̍t* gets the vertical-line tag, that numbers are split off (`1943-ngièn`), that no tone marks leak into the input, that headings and English sentences are dropped, and that the split is by article and reproducible.
- **[docs/data_card.md](docs/data_card.md):** the data card for your report.
- [visualize_hakwiki.py](visualize_hakwiki.py) now uses the same syllable filter from `data.py`, so the charts and the training data can't drift apart. I regenerated three of the charts, which shifted slightly.

Each sentence in the output looks like this:
`{"syllables": ["ki", "chhai", "ngien", …], "tags": ["grave", "none", "grave", …], "caps": […], "word_ids": […], "template": false, "raw": "…"}`

## The data card
| split | articles | sentences | Hakka syllables |
|---|---|---|---|
| train | 7,544 | 18,443 | 316k |
| val | 943 | 2,243 | 39k |
| test | 943 | 2,363 | 40k |

- The tone shares are almost identical across the three splits, so the split is balanced.
- **6.7% of test words never appear in training.** They make up 9.4% of test syllables, about 3,800, which is enough for experiment 2.
- About 15% of sentences are flagged as templates, for the template-free evaluation.

## Two problems I caught and fixed
1. **The heading rule was throwing away real Hakka text.** My first version dropped every short line without punctuation, which lost about 164k syllables. Most of that was genuinely repeated headings, but **about 27k syllables were unique lines like lists and names.** Now a line is dropped only if it has no punctuation *and* appears in 5 or more articles.
2. **English sentences were leaking in.** Sentences like *"Among Us is a 2018 online multiplayer…"* passed the spelling filter, and every word would have become a fake "no mark" label. A sentence must now have at least 20% tone-marked syllables; real Hakka has about 60%. I also raised the syllable length limit to 7 letters, because valid syllables like *chhiung* were being marked as foreign.

## Known leftovers (small)
- A few mixed lines remain, such as Chinese characters with romanized Hakka in the same sentence, or another romanization (*saam-sap-ngie*). They're too rare to matter much.
- Common foreign words like *de* and *do* correctly become X, but some short foreign words that follow the spelling rules still count as Hakka.

**Next is step 2, the baselines.** The 9.4% of test syllables inside unseen words is where the lookup baselines should struggle and where your model has to show it adds something.

---

### You · 2026-11-11 21:31 UTC

Commit and push

---

### Claude · 2026-11-11 21:31 UTC

I committed everything as **`e1f8ce7`**: "Add data cleaning pipeline with article-level splits". It's pushed to [DuckTheDuke/deeplearning_finalproject](https://github.com/DuckTheDuke/deeplearning_finalproject) on `main`.

The commit contains:
- the cleaning module
- its 23 tests
- `docs/data_card.md`
- the updated plotting script and three regenerated charts

The processed JSONL files stay local, since `data/` is ignored by git. On the 4070 machine, run `uv run python -m hakka_tones.data` to rebuild them; the fixed seed gives the same split. That command expects the data at `data/hakwiki.parquet`, so download and rename it there first, as described earlier.

---

### You · 2026-11-11 21:43 UTC

Yes, build baselines

---

### Claude · 2026-11-11 21:45 UTC

The baselines are done: the best one reaches 93.4% on test but only 71% on unseen words. I'm checking the results for anything odd before handing over.

Step 2 is done. The three baselines are built and scored, and they show exactly where your neural model has room to win.

## Results (test set, 40,299 Hakka syllables)

| model | all | seen words | **unseen words** | sentence exact |
|---|---|---|---|---|
| syllable majority | 78.9% | 80.2% | **65.9%** | 17.7% |
| word majority | 92.1% | 94.8% | **65.9%** | 53.1% |
| linear CRF (`sklearn-crfsuite`) | **93.4%** | 95.7% | **71.4%** | 58.9% |

The full tables are in [docs/baselines.md](docs/baselines.md), including validation results and per-tone F1. They're also logged to MLflow under the `baselines` experiment.

## What this means for your project
- **The word lookup is strong (92%), as expected.** Overall accuracy won't be where your model stands out.
- **Unseen words are the real test:** at most 71%, about 22 points lower. Your BiLSTM-CRF has to beat **71.4%** here for experiment 2 to show something.
- **Even seen words aren't solved (~95%).** 299 training words have a common second reading because the same toneless spelling is a different word, like *chung* (acute 1,265 times vs. circumflex 665) or *vi* (grave vs. none). Only context can resolve these, which is the case for the BiLSTM.
- **The non-deep CRF adds only about 1.3 points over lookup.** That's a useful comparison for experiment 1: a CRF on handcrafted features vs. a CRF on learned BiLSTM features.
- **The vertical-line tone is easiest (F1 0.967),** because it only occurs on syllables ending in -p/-t/-k.
- **A spelling inconsistency to mention in the report:** *ngit-pun* (日本, Japan) is written *ngi̍t* 251 times and *ngit* 174 times. That's a real source of label noise.

## Files
- **[src/hakka_tones/evaluate.py](src/hakka_tones/evaluate.py):** shared scoring for every model: accuracy overall and on seen/unseen words and template/non-template sentences, per-tone F1, macro-F1 and sentence exact match. **Use it for the neural model too,** so the numbers are comparable.
- **[src/hakka_tones/baselines.py](src/hakka_tones/baselines.py):** the three baselines. Run them with `uv run python -m hakka_tones.baselines`; the CRF takes about 25 s.
- **[tests/test_baselines.py](tests/test_baselines.py):** 11 new tests, 34 in total, all passing.
- MLflow now writes a local `mlflow.db` file, so I added it to `.gitignore`.

**Next is step 3: your from-scratch CRF.** That's the part you should write yourself from the equations. I can set up the test harness first (the brute-force check, the `torchcrf` comparison and gradcheck) so you know right away when your implementation is correct.

---

### You · 2026-11-11 21:49 UTC

Commit and push

---

### Claude · 2026-11-11 21:50 UTC

I committed everything as **`23acbd5`**: "Add non-deep baselines and shared evaluation". It's pushed to [DuckTheDuke/deeplearning_finalproject](https://github.com/DuckTheDuke/deeplearning_finalproject) on `main`.

The commit has `baselines.py`, `evaluate.py`, their tests, `docs/baselines.md` and the `.gitignore` rule for `mlflow.db`. Nothing is left uncommitted.

---

### You · 2026-11-16 22:15 UTC

Yes, set it up

---

### Claude · 2026-11-16 22:17 UTC

The skeleton and tests are written. Now I'm checking the tests themselves against a private working CRF, so you can trust a pass or a fail.

The harness is ready. You have a CRF skeleton with three methods to fill in and 18 tests that tell you when each one is right.

## What you write
[src/hakka_tones/crf.py](src/hakka_tones/crf.py) has the class, the parameters (`transitions`, `start`, `end`) and the loss wiring already in place. Three methods raise `NotImplementedError`, each with its equation in the docstring:

1. **`score_sequence`**: the score of one given tag sequence. Start here; it's the easiest.
2. **`log_partition`**: the forward algorithm (log Z), in log space with `logsumexp`.
3. **`viterbi_decode`**: the same recursion with `max` and backpointers.

Run the tests as you go:

```bash
uv run pytest tests/test_crf.py -x
```

`-x` stops at the first failure. The tests are ordered so `score_sequence` is checked first.

## What the tests check
[tests/test_crf.py](tests/test_crf.py), all in float64:

| Kind | Tests |
|---|---|
| **By hand** | One 3-token score worked out term by term |
| **Brute force** | log Z and the Viterbi path against all 81 sequences (T = 4, K = 3); probabilities over all sequences sum to 1 |
| **Library** | Same loss and same Viterbi paths as `pytorch-crf`, 3 random seeds, mixed sentence lengths |
| **Masking** | Garbage in padded positions changes nothing; a batch gives the same answer as one sentence at a time |
| **Stability** | A 300-token sentence with large scores stays finite |
| **Gradients** | `gradcheck` on emissions and all three parameters; the emission gradient equals marginal minus gold; the transition gradient equals expected minus observed counts |

The last two gradient tests are the formulas you'll derive in the oral quiz, so reading them is good preparation.

## How I know the tests are right
- I wrote a working CRF privately and ran the harness against it: **18 of 18 pass.** It is not in the repo.
- I then broke that CRF in six ways (ignoring the mask, dropping the end scores, transposing the transition matrix, and so on). **Every bug failed between 4 and 8 tests.**

## Current state
- `uv run pytest` shows **18 failed, 34 passed.** The 18 failures are all the `NotImplementedError` placeholders, which is expected until you fill them in.
- The skeleton and tests are not committed yet.

## Tips
- Convention: `transitions[i, j]` is the score of tag *i* followed by tag *j*. Mixing up the two indices is the most common bug.
- For padding, keep the previous `alpha` at masked positions with `torch.where`.
- Loop over time steps only, never over sentences in the batch.

If you get stuck on a failing test, paste the output here and I'll help you find the bug without handing you the answer.

---

### You · 2026-11-18 21:58 UTC

I've finished the linear chain crf layer can you push

---

### Claude · 2026-11-18 21:58 UTC

Your CRF passes everything, and it's pushed.

I ran the tests first: **all 18 CRF tests pass, and the full suite is 52 of 52.** That means your implementation matches the brute-force enumeration and `pytorch-crf`, passes `gradcheck`, and produces the closed-form gradients: marginal minus gold for emissions, expected minus observed counts for transitions.

The commit is **`0198531`**: "Add from-scratch linear-chain CRF layer with test harness". It's on `main` at [DuckTheDuke/deeplearning_finalproject](https://github.com/DuckTheDuke/deeplearning_finalproject) and contains your `crf.py` and `tests/test_crf.py`.

**Quiz prep:** be ready to explain why `torch.where` on the mask keeps the previous `alpha`. That's what makes padding harmless: the last real `alpha` carries forward, so `+ self.end` is applied at each sentence's true end.

---

### You · 2026-11-18 21:59 UTC

can you explain what steps are in the project, what I've done so far and what I have to do

---

### Claude · 2026-11-18 21:59 UTC

Your project is **restoring tone marks in Hakka Pha̍k-fa-sṳ text** with a BiLSTM-CRF. The input is a toneless syllable sequence (*ki chhai ngien*) and the model predicts each syllable's tone (*kì chhai ngièn*). The required new mechanism is the CRF, which you implement from scratch.

## The full plan

| # | Step | Status |
|---|---|---|
| 0 | Choose the project, check the data exists, set up the uv environment | ✅ Done |
| 1 | Clean the data and split it by article into train/val/test | ✅ Done |
| 2 | Non-deep baselines and shared evaluation | ✅ Done |
| 3 | CRF layer from scratch, with correctness tests | ✅ **Done (your code)** |
| 4 | Vocabulary and data loading (IDs, padding, batches) | ⬜ Next |
| 5 | The model: syllable embedding + char CNN → BiLSTM → softmax or CRF head | ⬜ |
| 6 | Training loop with MLflow and gradient-norm logging; first full run | ⬜ |
| 7 | Experiments (3 seeds each) | ⬜ |
| 8 | Diagnostics: gradient norms, transition heatmap, saliency | ⬜ |
| 9 | Error analysis and the report | ⬜ |
| 10 | Oral quiz prep | ⬜ |

## What you've done so far

- **Data** ([docs/data_card.md](docs/data_card.md)): 10,246 Hakka Wikipedia articles cleaned down to 23k sentences and 395k Hakka syllables, split **by article** 80/10/10. Foreign words are tagged X and never scored. Repeated headings, English sentences and duplicate articles are removed. 23 tests cover the tricky cases. Of the test-set syllables, 9.4% are in words that never appear in training.
- **Data charts** (`figures/`): tone balance, tone ambiguity per syllable, article lengths and repeated lines, ready for the report.
- **Baselines** ([docs/baselines.md](docs/baselines.md)): these set the bar your model must beat.

  | | all | unseen words |
  |---|---|---|
  | syllable lookup | 78.9% | 65.9% |
  | word lookup | 92.1% | 65.9% |
  | linear CRF (non-deep) | **93.4%** | **71.4%** |

- **CRF** (`src/hakka_tones/crf.py`): your sequence scoring, forward algorithm and Viterbi pass all 18 tests, including brute force, `pytorch-crf`, `gradcheck` and the textbook gradient formulas.

All of it is committed and pushed to `main`.

## What's left

**4. Data loading.** Build the syllable and character vocabularies from training data only. Write a `Dataset` returning syllable IDs, character IDs, tag IDs and a mask, plus a `collate_fn` that pads each batch and groups similar lengths.

**5. Model.** Syllable embedding (128) + char CNN (64) → 2-layer BiLSTM (256 per direction) → emission layer → `--head softmax|crf`. Check the parameter count against the plan (~2.8M). X positions must be handled so they don't count in the loss: either mask them out or keep X as a tag the model learns, but either way they're never scored.

**6. Training.** Use `evaluate.py` so the numbers line up with the baselines. Log to MLflow, save the best checkpoint by validation accuracy, and **time one epoch** to confirm the budget (estimated 2–4 GPU-hours in total). First target: beat 78.9% (syllable lookup), then 93.4%.

**7. Experiments.** Write down each prediction *before* running it.
1. **CRF vs. softmax head**, same encoder.
2. **Seen vs. unseen words.** No new training needed; this comes from scoring experiment 1's models. **Your headline result is whether you beat 71.4% on unseen words.**
3. **Learning curve** at 10%, 30% and 100% of the training data.
4. *(Optional)* constrained decoding, e.g. no vertical-line tone on syllables without a -p/-t/-k ending.

**8. Diagnostics.** Per-layer gradient norms (the course's gradient hooks), a heatmap of the learned transition matrix, and saliency showing which neighboring syllables drive each prediction.

**9. Report.** Key equations, parameter count, gradient derivation, data card, baselines, experiment results with error bars, error analysis (tone confusions, seen vs. unseen), and limitations and ethics:
- dialect bias toward one written standard
- a few editors and bots wrote most of the wiki
- label noise like *ngi̍t* vs. *ngit*

**10. Quiz prep.** Derive the forward recursion and `∂L/∂E = P − 1[gold]` by hand, run Viterbi on 3 tokens, and explain the masking and why the CRF adds only 48 parameters.

## Timing
Steps 4–6 belong in this week (week 3), and they're mostly plumbing, so they should go quickly. Step 7 needs about 30 short training runs, and step 9 needs real writing time. Leave the final week for the report and quiz prep.

Want me to build step 4, the vocabulary and data loader, here?

---

### You · 2026-11-18 22:03 UTC

yes, build the data loader

---

### Claude · 2026-11-18 22:05 UTC

The data loader is built and tested. Step 4 is done.

## What's in [src/hakka_tones/loader.py](src/hakka_tones/loader.py)
- **Vocabularies, built from training data only:**
  - Syllables: 3,199 entries. A syllable seen only once in training becomes `<unk>`, so the model learns an "unknown" embedding it can use at test time.
  - Characters: 22, the Pha̍k-fa-sṳ letters plus `ṳ`.
  - `save_vocabs` / `load_vocabs` store both, so a saved checkpoint can be reused later.
- **`TaggingDataset`:** converts every sentence to tensors once, up front.
- **`collate`:** pads each batch on the right and returns this dict:

  | key | shape | use |
  |---|---|---|
  | `syllables` | (B, T) | syllable embedding |
  | `chars` | (B, T, C) | character CNN |
  | `caps` | (B, T) | optional capitalization feature |
  | `tags` | (B, T) | targets |
  | `mask` | (B, T) | real tokens; **pass this to your CRF** |
  | `hakka_mask` | (B, T) | real Hakka syllables (not X); **what gets scored** |
  | `index` | (B,) | lines predictions back up with the records for `evaluate.py` |

- **`BucketBatchSampler`:** groups sentences of similar length into each batch, reshuffled every epoch with a fixed seed.
- **`get_loaders(batch_size, seed, train_fraction)`:** one call returns all three loaders and both vocabularies. `train_fraction=0.1` or `0.3` keeps that share of training *articles*, which is all experiment 3 (the learning curve) needs.

**How X tokens are handled:** they stay in the sentence with their own tag, so the CRF sees complete sentences and learns X as an easy class. They're excluded from scoring through `hakka_mask`.

## Checked on the real data
- Everything builds in **1.4 s**: 577 training batches of 32 sentences.
- **Padding overhead is 8.5%** (random batching would waste far more).
- The `<unk>` rate is 2.5% in train and 3.4% in test.
- **One batch went straight into your CRF on the M3 Pro's GPU (MPS):** the loss computed and Viterbi returned paths of the right lengths.

## One fix along the way
The first version built the character vocabulary from all tokens. That gave **2,769 characters**, because every Chinese character and foreign script inside X tokens got its own ID. Now it's built from Hakka syllables only (22 characters), and the other scripts map to `<unk>`.

**Tests:** [tests/test_loader.py](tests/test_loader.py) adds 8, so **60 of 60 pass.** They check padding, both masks, vocabularies built from training only, the round trip through save and load, the sampler covering every sentence exactly once and grouping similar lengths, and the `train_fraction` option.

**Next is step 5, the model:** syllable embedding + char CNN → BiLSTM → emission layer → softmax or your CRF.

---

### You · 2026-11-18 22:05 UTC

Commit and push

---

### Claude · 2026-11-18 22:06 UTC

I committed the data loader as **`182d1e4`**: "Add vocabularies and length-bucketed data loader". It's pushed to `main` at [DuckTheDuke/deeplearning_finalproject](https://github.com/DuckTheDuke/deeplearning_finalproject), and nothing is left uncommitted.

---

### You · 2026-11-18 22:06 UTC

what is going to be used to validate the results, is it going to use CHRF++  or BLUU or anything like that

---

### Claude · 2026-11-18 22:07 UTC

No. chrF++ and BLEU are the wrong kind of metric for this task, and the project doesn't use them.

## Why not BLEU or chrF++
They were built for **translation and text generation**, where the output can differ from the reference in length, word choice and order. They compare overlapping character or word n-grams to give partial credit for "close" output.

Your task is **sequence tagging.** The output has exactly one tone tag per input syllable, lined up 1:1. Nothing can be inserted, dropped or reordered, so you can check each position directly: right tone or wrong tone. N-gram overlap would only blur that. For example, BLEU would give a sentence with one wrong tone mark almost full marks, and it can't tell you *which* tone the model got wrong.

## What's used instead
Every model, baselines and neural alike, is scored by the same code in [src/hakka_tones/evaluate.py](src/hakka_tones/evaluate.py). Only Hakka syllables count; X tokens are skipped.

| Metric | What it answers |
|---|---|
| **Syllable accuracy** (overall) | What share of tones are right? The same as 1 − "tone error rate", the equivalent of a character error rate for this task |
| **Accuracy on unseen words** | Does the model generalize beyond memorized words? **Your headline number** (baseline to beat: 71.4%) |
| Accuracy on seen words | How well does it resolve ambiguous known words? |
| Accuracy on non-template sentences | Is the score inflated by repeated bot sentences? |
| **Per-tone F1** + macro-F1 | Is it good on the rare tones too (e.g. the vertical line, 5%), or just "no mark" (41%)? |
| Sentence exact match | What share of sentences are perfect? The CRF should help most here |

Accuracy is the standard for this kind of problem. Diacritic restoration for Vietnamese, Arabic and Yoruba is usually reported as word- or character-level accuracy or error rate, not BLEU.

## How you'll show differences are real
- **3 seeds per configuration,** reported as mean ± standard deviation. The training script will do this.
- To compare two specific models, e.g. CRF vs. softmax head, a **paired bootstrap** over test sentences or a **McNemar test** on the syllables each model gets right tells you whether a 0.5-point gap is real. I can add either to `evaluate.py` when we get to the experiments. This is what markers expect, rather than BLEU-style scores.

---

### You · 2026-11-29 23:35 UTC

what is the next step in this projet

---

### Claude · 2026-11-29 23:35 UTC

The next step is **step 5, the model**, and you should go straight on to **step 6, training**, right after it.

Nothing has changed in the repo since the data-loader commit (`182d1e4`) on Nov 18. Data, baselines, your CRF and the loader are all done, but no model has been trained yet.

## Step 5: the model (`src/hakka_tones/model.py`)
1. **Syllable embedding** (3,199 syllables → 128 dimensions)
2. **Character CNN** over each syllable's letters (22 characters → 32 dimensions, width-3 filters → 64 dimensions, max-pooled). This lets the model handle unknown syllables and see endings like -p/-t/-k.
3. **2-layer BiLSTM**, 256 hidden units per direction, using packed sequences so padding is skipped
4. **Emission layer** → 6 tag scores per syllable
5. **Head**, switched by a flag. This switch *is* experiment 1:
   - `softmax`: cross-entropy per syllable
   - `crf`: your `CRF` layer for the loss, with `viterbi_decode` for predictions
6. A parameter count printed per component. It should come to about 2.8M, matching the plan; you need this table for the report.

Plus tests: output shapes, padding has no effect on the output, and both heads train down to near-zero loss on a tiny batch.

## Step 6: training (`src/hakka_tones/train.py`)
- Adam, a small amount of dropout, early stopping on **validation accuracy** computed by `evaluate.py`, and a saved best checkpoint
- MLflow logging of loss, validation metrics and **per-layer gradient norms** (the course's gradient-hook diagnostic)
- Options: `--head`, `--seed`, `--train-fraction`, so every experiment is a single command
- Then the first real run: time one epoch, and check that it beats 78.9% (syllable lookup), then 93.4% (the linear CRF)

## Timing
It's Nov 29, and the plan put the model and first training run in week 2 and experiments in week 3, so **you're about a week behind.** If your deadline is in early December, I'd suggest:
- **Today or tomorrow:** steps 5–6 together, ending with one trained model per head.
- **Next 2–3 days:** the experiments, roughly 30 short runs. At about 1–2 minutes per run on the M3 Pro, that's an afternoon of compute.
- **The rest of the time:** diagnostics, the report and quiz prep.

What's your actual deadline? It decides whether the optional experiment 4 (constrained decoding) and the saliency analysis are worth doing.

---

### You · 2026-11-29 23:39 UTC

i think my actual deadline is december 7th

---

### Claude · 2026-11-29 23:39 UTC

December 7 gives you **8 days**. That's enough, as long as the model is training by tomorrow. Here's a day-by-day plan.

## Schedule

| Day | Date | Work | Done when |
|---|---|---|---|
| 1 | **Sun Nov 29** | Build the model (step 5) and training script (step 6) | Tests pass and a short training run works with both heads |
| 2 | Mon Nov 30 | First full runs, both heads. Time an epoch and fix anything odd | **Both heads beat the 93.4% baseline** (or you know why not) |
| 3 | Tue Dec 1 | **Experiments 1–3**: 2 heads × 3 seeds + learning curve (10% and 30%) × 2 heads × 3 seeds, about 18 runs. Start them in the morning and they're done by evening | All results in MLflow |
| 4 | Wed Dec 2 | Results tables with mean ± std, significance test (CRF vs. softmax), **diagnostics**: gradient-norm plot, transition heatmap | All figures for the report exist |
| 5 | Thu Dec 3 | Error analysis: tone confusions, seen vs. unseen words, examples of wins and failures. **Start writing**: method, equations, parameter count, data | Report about half written |
| 6 | Fri Dec 4 | Write results, discussion, limitations and ethics | Full draft |
| 7 | Sat Dec 5 | Revise. **Quiz prep**: derive the forward algorithm and the gradients by hand, explain every line of `crf.py` | Final draft |
| 8 | Sun Dec 6 | Buffer for anything that slipped, final read-through, submit early | Submitted |

## What to cut if you fall behind
1. **Cut first:** experiment 4 (constrained decoding) and saliency maps. They're optional.
2. **Then:** use 2 seeds instead of 3 for the learning curve.
3. **Never cut:** experiments 1–2 (CRF vs. softmax, unseen words), the gradient-norm diagnostic, and the math section. The requirements need these.

## Two things to confirm
- **Is Dec 7 the deadline for the report, the code, or both?** And when is the **oral quiz**? If the quiz is on or after the 7th, you'll want a few hours of practice on Dec 6.
- **Check the course page for a required report format or length,** since that affects how long days 5–7 take.

Shall I start on the model and training script now?

---

### You · 2026-11-29 23:39 UTC

yes

---

### Claude · 2026-11-29 23:42 UTC

The model and training script are written and all 69 tests pass. A short smoke run worked for both heads on the M3 Pro.

Full training runs for both heads (seed 0) are now going in the background. I'll report the results when they finish, probably in 15–30 minutes.

---

### You · 2026-11-30 00:07 UTC

is there a way to but the training logs onto weights and biases

---

### Claude · 2026-11-30 00:07 UTC

Yes. W&B (Weights & Biases) can log the same numbers the training script already sends to MLflow: loss, validation metrics per epoch, gradient norms and test results. You'd get live charts in the browser and can compare runs side by side.

## How I'd add it
- **Keep MLflow** as well. Your course lists MLflow as one of its tools, so the report should still show it.
- Add an optional **`--wandb`** flag to `train.py`. Without the flag, nothing changes. With it, each run also calls `wandb.init(project="hakka-tones", name="crf-seed0", config=…)` and sends every metric to both places through one small logging function, so the two can't disagree.
- Add `wandb` with `uv add wandb`.

## What you need to do once
1. Create a free account at [wandb.ai](https://wandb.ai). Students get the free academic tier.
2. Log in from the project folder, and **paste your API key yourself** when it asks; I won't type keys for you:
   ```bash
   uv run wandb login
   ```
   The key is stored in `~/.netrc`, outside the repo, so it won't end up on GitHub.

After that, every run is one flag:

```bash
uv run python -m hakka_tones.train --head crf --seed 0 --wandb
```

**Runs already finished**, like the two training now, only exist in MLflow. To get them into W&B, rerun them with `--wandb`; each takes only minutes. W&B can also import from MLflow, but rerunning is simpler.

Want me to add the `--wandb` option now? The background training isn't affected, because it already loaded the current code.

---

### You · 2026-11-30 00:10 UTC

sure

---

### Claude · 2026-11-30 00:12 UTC

W&B logging is added, and the first full training runs finished. The results are worse than expected, and I think I know why.

## W&B option
`--wandb` now sends every metric to both MLflow and W&B through one `Tracker` class in [train.py](src/hakka_tones/train.py):
- **Gradient norms** are plotted against training steps; **loss and validation metrics** against epochs.
- **Final test scores** go to the run summary.
- **Runs that differ only by seed share a group** (e.g. `crf`, `softmax-frac0.3`), so W&B can average the seeds for you.

I tested it in offline mode, and all 69 tests still pass. I added the local `wandb/` folder to `.gitignore`. You'd already added `wandb` to the dependencies.

To use it, log in once and paste your API key yourself:

```bash
uv run wandb login
```

`wandb status` shows `api.forge.coreweave.com` as its server address. That looks like this wandb version's default (CoreWeave owns W&B), but check that the login prompt sends you to the real W&B site before you paste a key.

## First full results (seed 0, about 12 minutes per run on the M3 Pro)

| model | test all | test unseen words | best epoch |
|---|---|---|---|
| word lookup (baseline) | 92.1% | 65.9% | n/a |
| **linear CRF (baseline)** | **93.4%** | **71.4%** | n/a |
| BiLSTM + softmax | 91.3% | 68.7% | 26 |
| BiLSTM + **your CRF** | 91.8% | 70.0% | 22 |

The **CRF head beats softmax** (+0.4 overall, +1.3 on unseen words), which is the direction experiment 1 predicts. But **both neural models are below the non-deep linear CRF.** You can't present that as the main result yet.

## Probable cause: the model can't see word boundaries
The input is only the list of syllables. The model doesn't know that *fa-ho̍k-kâ* is one word and *ki he* is two. The linear CRF gets that directly through its `word` and `pos_in_word` features, and the word lookup uses it too. That's exactly where both baselines get their strength.

**Fix:** add a small **word-position embedding**: begin, inside or end of a word, or a single-syllable word (4 × 16). The data already has this as `word_ids`. It adds about 100 parameters to the embeddings and a few thousand to the first BiLSTM layer. A capitalization embedding is equally cheap. Both are input features, not a change to the method, so the experiment design stays the same.

Retraining both heads takes about 25 minutes. If they then beat 93.4%, the experiments (about 18 runs, roughly 3.5 hours) can run tomorrow, still on schedule.

---

### You · 2026-11-30 00:33 UTC

Commit as is first

---

### Claude · 2026-11-30 00:33 UTC

I committed the current state as **`e804538`**: "Add BiLSTM tagger, training script, and optional W&B logging". It contains `model.py`, `train.py`, `tests/test_model.py`, the `wandb` dependency and the `.gitignore` rule.

**It's not pushed.** You only asked to commit this time, and when I first tried to commit and push in one step, Claude Code's permission check blocked it. So `main` is one commit ahead of GitHub. Tell me to push whenever you want it there.

---

### You · 2026-11-30 00:37 UTC

Push first

---

### Claude · 2026-11-30 00:37 UTC

I pushed **`e804538`** to `main` on [DuckTheDuke/deeplearning_finalproject](https://github.com/DuckTheDuke/deeplearning_finalproject), and your local `main` now matches GitHub.

---

### You · 2026-11-30 00:41 UTC

Yes, add it

---

### Claude · 2026-11-30 00:41 UTC

Now the model side.

The word-position and capitalization features are in, and all 70 tests pass. Both heads are now retraining with them in the background, which takes about 25 minutes. I moved the first results to `checkpoints/v1-no-wordpos/` so you can still compare against them. I'll report back when the runs finish.

---

### You · 2026-11-30 01:12 UTC

<task-notification>
<task-id>b5wp3azy3</task-id>
<tool-use-id>toolu_012PCU4sJhGHiPAfDcU7m3m4</tool-use-id>
<output-file>/private/tmp/claude-501/-Users-sunnycheung-GitHub-deeplearning-finalproject/25e86ddd-07ab-4240-bcf5-4ad6738112a3/tasks/b5wp3azy3.output</output-file>
<status>completed</status>
<summary>Background command "Keep the first results aside and retrain both heads with word positions" completed (exit code 0)</summary>
</task-notification>

---

### Claude · 2026-11-30 01:13 UTC

The word-position feature fixed most of the gap. The neural models now match the strongest baseline.

## Test results (seed 0)

| model | all | seen | **unseen** | non-template | macro-F1 | sentence exact |
|---|---|---|---|---|---|---|
| word lookup (baseline) | 92.1% | 94.8% | 65.9% | 91.4% | 91.9% | 53.1% |
| **linear CRF (baseline)** | **93.4%** | 95.7% | **71.4%** | 92.8% | 93.3% | 58.9% |
| BiLSTM + softmax, no word position | 91.3% | 93.7% | 68.7% | 90.5% | 91.1% | 55.3% |
| BiLSTM + CRF, no word position | 91.8% | 94.0% | 70.0% | 91.0% | 91.6% | 56.2% |
| BiLSTM + softmax, **+ word position** | 93.0% | 95.3% | 70.7% | 92.4% | 92.9% | 59.1% |
| BiLSTM + **CRF**, **+ word position** | **93.4%** | 95.6% | **71.7%** | 92.8% | 93.3% | **60.3%** |

## What this shows
- **Word boundaries were the missing piece:** about +1.7 points for both heads. That's a good ablation result for the report: the BiLSTM was weaker than lookup because it couldn't see which syllables form one word.
- **Your CRF head still beats softmax** on every column: +0.35 overall, +1.0 on unseen words, +1.2 on sentence exact match. That's the direction experiment 1 predicts. It's one seed, so we can't call it real until the 3-seed runs and a significance test.
- **The BiLSTM-CRF now ties the non-deep linear CRF** (93.37% vs. 93.4%, unseen 71.7% vs. 71.4%) and beats it on whole sentences (60.3% vs. 58.9%). It does **not** clearly beat it yet.

## Why a short tuning pass may be worth it
- **The softmax run was still improving at epoch 30,** the cap, so it wasn't trained to convergence. The CRF peaked at epoch 26.
- The model has 2.97M parameters and only 316k training syllables, so **stronger regularization** may help unseen words most. Two cheap options: higher dropout (0.5), and *word dropout*, which randomly replaces about 10% of training syllables with `<unk>` so the model leans on its character CNN and context.

**A plan that fits your schedule:** tonight, run about 3 configurations for the CRF head (50 epochs; dropout 0.5; dropout 0.5 with word dropout), choosing **only by validation accuracy**, never test. That's about 40 minutes. Then lock the best configuration for both heads and run the experiments tomorrow as planned.

**If tuning doesn't help,** the honest result is still a solid one: a neural CRF that matches a strong feature-engineered CRF without handcrafted features, plus a measured CRF-vs-softmax gain.

The word-position changes (loader, model, tests) aren't committed yet.

---

### You · 2026-11-30 21:21 UTC

Yes, tune briefly

---

### Claude · 2026-11-30 21:21 UTC

I added a `--word-dropout` option; a new test checks it only acts during training, and all 71 tests pass. Three tuning configurations for the CRF head are now training in parallel:

- **A:** current settings, but up to 50 epochs
- **B:** dropout 0.5
- **C:** dropout 0.5 plus 10% word dropout

The winner will be chosen by validation accuracy only. This should take about an hour, and I'll report back when they finish.

---

### You · 2026-11-30 21:21 UTC

<task-notification>
<task-id>bhwc2dfdr</task-id>
<tool-use-id>toolu_01AovMcTgoDyLPbQdaapd2UT</tool-use-id>
<output-file>/private/tmp/claude-501/-Users-sunnycheung-GitHub-deeplearning-finalproject/25e86ddd-07ab-4240-bcf5-4ad6738112a3/tasks/bhwc2dfdr.output</output-file>
<status>failed</status>
<summary>Background command "Train three CRF tuning configurations in parallel" failed with exit code 1</summary>
</task-notification>

---

### Claude · 2026-11-30 21:21 UTC

My launch command was wrong: zsh passed the shared options as one argument, so all three runs exited immediately. Relaunching with the options written out.

All three tuning runs have been relaunched correctly. I'll report the validation results when they finish, in about an hour.

---

### You · 2026-11-30 21:23 UTC

will you still work even if i close my laptop and lose wifi connection

---

### Claude · 2026-11-30 21:23 UTC

Partly. The training and I depend on different things.

**The training runs on your Mac, not in the cloud.**
- **Losing Wi-Fi is fine.** Training uses no internet: the data, MLflow logs and checkpoints are all local. These tuning runs aren't using W&B either.
- **Closing the lid is not fine.** On a MacBook, closing the lid puts it to sleep, and sleep **pauses** the training. The processes freeze instead of crashing, and pick up again when you open the lid, but no progress is made while it's closed. One exception: the Mac stays awake with the lid closed if it's plugged into power *and* connected to an external display (clamshell mode).

**I need a connection to respond.** Without Wi-Fi I can't read results or start the next step. When you reconnect and open the app, the session is still here; the notification that the runs finished will be waiting, and I'll continue from there.

## What to do
- **Best:** leave the laptop **open and plugged in**, even if you walk away. The screen can turn off; that doesn't pause anything. The three runs need about an hour.
- **If you have to close it:** that's okay. The runs resume when you open it again; they just finish later.
- **To keep it from dozing off while idle with the lid open,** I can turn on the Claude app's keep-awake setting for this session. That stops idle sleep, but not sleep from closing the lid.

Should I turn keep-awake on?

---

### You · 2026-11-30 21:55 UTC

<task-notification>
<task-id>boeqhgyau</task-id>
<tool-use-id>toolu_01Sm1Sp8dwjUy4f13CBMgZJd</tool-use-id>
<output-file>/private/tmp/claude-501/-Users-sunnycheung-GitHub-deeplearning-finalproject/25e86ddd-07ab-4240-bcf5-4ad6738112a3/tasks/boeqhgyau.output</output-file>
<status>completed</status>
<summary>Background command "Relaunch the three CRF tuning runs in parallel" completed (exit code 0)</summary>
</task-notification>

---

### Claude · 2026-11-30 21:56 UTC

The tuning runs finished. **None of the changes beat your current settings**, so the config is ready to lock.

## Validation results (CRF head, seed 0)
I chose by validation only; test was not used to pick.

| config | best epoch | **val all** | val unseen | sentence exact |
|---|---|---|---|---|
| **current** (dropout 0.3, max 30 epochs) | 26 | **93.53%** | 75.0% | 60.7% |
| A: same, max 50 epochs | 17 | 93.48% | 75.1% | 60.2% |
| B: dropout 0.5 | 50 (cap) | 93.21% | **76.2%** | 59.3% |
| C: dropout 0.5 + 10% word dropout | 50 (cap) | 92.98% | 76.0% | 58.9% |

## What it means
- **Run A shows how big the noise is.** It's the same configuration as the current one, but it landed 0.05 points lower and peaked at a different epoch, because GPU training isn't perfectly repeatable. Differences under about 0.3 points are noise, which is why the experiments use 3 seeds.
- **Stronger regularization (B, C) helped unseen words by about 1 point but cost about 0.3–0.5 overall.** Both were still improving at the 50-epoch cap, so they're slower, not clearly better. It's a trade-off rather than a win, so the simple config stays.
- **Word dropout didn't help** on top of dropout 0.5. That's worth one sentence in the report as a negative result.

## Locked config for the experiments
Dropout 0.3, no word dropout, learning rate 1e-3, batch size 32, **max 40 epochs** with patience 5. I raised the cap from 30 because the softmax run hit 30 while still improving, and both heads should get the same chance.

**The experiments:** 2 heads × 3 seeds on the full training data, plus 2 heads × 3 seeds at 10% and at 30%. That's 18 runs. Six of them (the 10% runs) are fast. Running 3 at a time on the M3 Pro, it's roughly 2–3 hours. Keep the laptop open and plugged in while they run.

The code changes (word position, capitalization, word dropout, tests) are still uncommitted.

---

### You · 2026-12-02 23:47 UTC

how do i move this session to my windows computer with my 4070 to do the training

---

### Claude · 2026-12-02 23:48 UTC

You can't move this session itself. It lives on your Mac, and the app has no way to hand it to another computer. What you *can* do is move the **project**: GitHub already holds the code, so the Windows PC only needs a copy plus a new Claude session that knows where things stand.

## Before you switch (on the Mac)
1. **Push the latest code.** The word-position, capitalization and word-dropout changes are **still uncommitted**, and the Windows PC won't get them otherwise.
2. **Set the locked config as the defaults** in `train.py` (max 40 epochs), so the PC runs the right settings.
3. **Write handoff notes** into the repo (a `CLAUDE.md`) covering the config, the experiment list and the results so far. A new Claude session on Windows reads that file automatically. I'd also add a small script that runs all 18 experiment runs with one command.

I can do all three in a few minutes.

## On the Windows PC
1. **Update the NVIDIA driver** for the 4070 (GeForce Experience or nvidia.com). The CUDA 12.8 build of PyTorch needs driver 570 or newer.
2. **Install Git** from git-scm.com, and **uv** in PowerShell:
   ```powershell
   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
   ```
3. **Clone the project and install everything.** `uv sync` gets the CUDA build of PyTorch automatically on Windows; I checked that the lockfile has the Windows wheels.
   ```powershell
   git clone https://github.com/DuckTheDuke/deeplearning_finalproject.git
   ```
   ```powershell
   cd deeplearning_finalproject; uv sync
   ```
4. **Check the GPU.** This should print `True NVIDIA GeForce RTX 4070`:
   ```powershell
   uv run python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
   ```
5. **Get the data and rebuild the splits.** The fixed seed gives exactly the same split as on the Mac:
   ```powershell
   uv run hf download wikimedia/wikipedia --repo-type dataset --include "20231101.hak/*" --local-dir data/
   ```
   ```powershell
   Move-Item data/20231101.hak/train-00000-of-00001.parquet data/hakwiki.parquet; uv run python -m hakka_tones.data
   ```
6. **Open the Claude desktop app on Windows,** start a new Code session in the `deeplearning_finalproject` folder, and ask it to read `CLAUDE.md` and launch the experiments.

## Things to know
- **Your Mac results don't carry over.** Checkpoints, MLflow runs and the tuning runs are local and ignored by git. That's fine: all 18 experiment runs should come from the same machine anyway, so the 4070 reruns everything. A summary of the earlier numbers will be in `CLAUDE.md`.
- **Expect each run to take a few minutes on the 4070**, quicker than about 12 on the Mac. The model is small and the CRF loop is partly limited by the CPU, so running 3 at a time is a good use of the GPU.
- **Alternative:** if you'd rather drive the PC from this session, you'd have to set up an SSH server on Windows and add it as an SSH connection in the app. You have none saved right now, and it's more setup than the steps above.

Shall I commit and push the pending changes, set the defaults, and write `CLAUDE.md` plus the experiment script now?

---

### You · 2026-12-02 23:53 UTC

yes, do all three

---

### Claude · 2026-12-02 23:56 UTC

Tests pass (72). Now writing `CLAUDE.md`.

I've done all three and pushed them to GitHub as commit `c81ad0f`. All 72 tests pass.

- **Pending changes committed:** the word-position, capitalization and word-dropout features, plus their tests.
- **Locked config is now the default:** `train.py` stops at 40 epochs at most. The other settings were already the defaults.
- **[CLAUDE.md](CLAUDE.md):** notes for the next Claude session. It covers the course requirements, setup, the locked config, the experiment plan with your predictions, results so far, the remaining to-do list, and our working rules (push only when you say so; never type API keys). A new session in that folder reads it automatically.
- **[experiments.py](src/hakka_tones/experiments.py):** one command runs all 18 experiment runs, 3 at a time. It skips runs that are already finished, so if something crashes you just run it again. It then writes `docs/experiments.md` with the mean ± std across seeds. I tested the scheduling and the summary table, but not a real full training run through it.

On the Windows PC, follow the setup steps from before. Then start all the experiment runs:
```bash
uv run python -m hakka_tones.experiments
```
Add `--wandb` if you want W&B logging, after running `wandb login` once. Each run writes its log to `checkpoints/logs/`. When everything finishes, the summary is in `docs/experiments.md`.

If a run fails with a "database is locked" error, it's because the 3 parallel runs share one MLflow database. Just rerun the command and it will redo only the failed runs.

---

### You · 2026-12-10 06:00 UTC

can you make a transcript of this chat
