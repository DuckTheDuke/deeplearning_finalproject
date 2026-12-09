# Hakka tone-mark restoration

Restoring Pha̍k-fa-sṳ tone marks in Hakka Wikipedia text with a from-scratch BiLSTM-CRF.

## Setup

```bash
uv sync
```

On macOS this installs PyTorch with MPS (Apple GPU) support; on Linux/Windows it installs the CUDA 12.8 build for NVIDIA GPUs.

## Data check

Download `20231101.hak/train-00000-of-00001.parquet` from
[wikimedia/wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia), then:

```bash
uv run python check_hakwiki.py path/to/train-00000-of-00001.parquet
```

## Results

Test set, mean ± std over 3 seeds (from `docs/experiments.md`; significance tests and the learning curve are there too).

| head | all | seen words | unseen words | macro-F1 | sentence exact |
|---|---|---|---|---|---|
| BiLSTM-CRF | 93.39 ± 0.16% | 95.61 ± 0.15% | 71.90 ± 0.38% | 93.29 ± 0.15% | 60.15 ± 0.65% |
| BiLSTM-softmax | 93.18 ± 0.07% | 95.44 ± 0.10% | 71.30 ± 0.28% | 93.05 ± 0.06% | 59.71 ± 0.73% |

Hardware used: one NVIDIA RTX 4070 (12 GB), 3 runs at a time. All 18 runs took under 1 GPU-hour in total
(57.8 minutes of summed run time in W&B; course budget: 20). The longest run, crf-seed0, took 8 min 1 s.

## License

The code is released under the [MIT License](LICENSE).

The data is not part of this repository. It comes from Hakka Wikipedia via
[wikimedia/wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia) (dump `20231101.hak`), whose text is
licensed [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The example sentences quoted in
`docs/` are Hakka Wikipedia text under that license, as would be any processed splits or models derived from it.
