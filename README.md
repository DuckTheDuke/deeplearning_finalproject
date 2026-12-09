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

## License

The code is released under the [MIT License](LICENSE).

The data is not part of this repository. It comes from Hakka Wikipedia via
[wikimedia/wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia) (dump `20231101.hak`), whose text is
licensed [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The example sentences quoted in
`docs/` are Hakka Wikipedia text under that license, as would be any processed splits or models derived from it.
