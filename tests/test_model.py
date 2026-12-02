import pytest
import torch

from hakka_tones.data import TAGS, sentence_record
from hakka_tones.loader import TaggingDataset, build_vocabs, collate
from hakka_tones.model import Tagger

SENTENCES = ["Kì he yit-chak fa-ho̍k-kâ.", "Kì chhai Nobel Fa-ho̍k-kâ.", "Sṳ̀n he sṳ́.",
             "Ngìn-khiéu he thai-to chhai Mî-koet."]
RECORDS = [{**sentence_record(s), "template": False} for s in SENTENCES]


def setup(head, seed=0, dropout=0.0):
    torch.manual_seed(seed)
    syllables, chars = build_vocabs(RECORDS, min_syllable_count=1)
    ds = TaggingDataset(RECORDS, syllables, chars)
    model = Tagger(len(syllables), len(chars), len(TAGS), head=head, syllable_dim=16, char_dim=8,
                   char_out=8, hidden=16, dropout=dropout)
    return model, ds


@pytest.mark.parametrize("head", ["crf", "softmax"])
def test_shapes_and_prediction_lengths(head):
    model, ds = setup(head)
    batch = collate([ds[i] for i in range(len(ds))])
    em = model.emissions(batch)
    assert em.shape == (*batch["syllables"].shape, len(TAGS))
    assert [len(p) for p in model.predict(batch)] == batch["mask"].sum(1).tolist()
    assert model.loss(batch).ndim == 0


@pytest.mark.parametrize("head", ["crf", "softmax"])
def test_padding_does_not_change_outputs(head):
    model, ds = setup(head)
    model.eval()
    batch = collate([ds[i] for i in range(len(ds))])
    with torch.no_grad():
        batched = model.emissions(batch)
        for i in range(len(ds)):
            alone = model.emissions(collate([ds[i]]))
            n = alone.shape[1]
            torch.testing.assert_close(batched[i, :n], alone[0], atol=1e-5, rtol=0)
    assert model.predict(batch) == [model.predict(collate([ds[i]]))[0] for i in range(len(ds))]


@pytest.mark.parametrize("head", ["crf", "softmax"])
def test_overfits_a_tiny_batch(head):
    model, ds = setup(head)
    batch = collate([ds[i] for i in range(len(ds))])
    opt = torch.optim.Adam(model.parameters(), lr=0.05)
    first = model.loss(batch).item()
    for _ in range(150):
        opt.zero_grad()
        loss = model.loss(batch)
        loss.backward()
        opt.step()
    assert loss.item() < 0.05 * first
    model.eval()
    gold = [[t for t, m in zip(row, mask) if m] for row, mask in zip(batch["tags"].tolist(), batch["mask"].tolist())]
    assert model.predict(batch) == gold


def test_word_dropout_only_in_training():
    model, ds = setup("crf")
    model.word_dropout = 1.0  # every syllable id hidden
    batch = collate([ds[i] for i in range(len(ds))])
    unk_batch = {**batch, "syllables": batch["syllables"].masked_fill(batch["mask"], 1)}
    model.eval()
    with torch.no_grad():
        assert not torch.allclose(model.emissions(batch), model.emissions(unk_batch))
    model.train()
    model.dropout.p = 0.0
    model.lstm.dropout = 0.0
    with torch.no_grad():
        torch.testing.assert_close(model.emissions(batch), model.emissions(unk_batch))


def test_parameter_counts_add_up_and_crf_is_tiny():
    crf_model, _ = setup("crf")
    softmax_model, _ = setup("softmax")
    counts = crf_model.parameter_counts()
    assert sum(v for k, v in counts.items() if k != "total") == counts["total"]
    assert counts["CRF"] == len(TAGS) ** 2 + 2 * len(TAGS) == 48
    assert counts["total"] - softmax_model.parameter_counts()["total"] == 48


def test_gradient_norms_cover_every_component():
    model, ds = setup("crf")
    model.loss(collate([ds[i] for i in range(len(ds))])).backward()
    norms = model.gradient_norms()
    assert set(norms) == {"syllable_embed", "char_cnn", "word_features", "emission", "lstm_l0", "lstm_l1", "crf"}
    assert all(v > 0 for v in norms.values())


def test_full_size_parameter_count():
    model = Tagger(3199, 24, len(TAGS), head="crf")
    counts = model.parameter_counts()
    assert counts["BiLSTM layer 1"] == 2 * (4 * 256 * (216 + 256) + 8 * 256)  # 128 + 64 + 16 + 8 inputs
    assert counts["word-position embedding"] == 5 * 16 and counts["capitalization embedding"] == 2 * 8
    assert counts["BiLSTM layer 2"] == 2 * (4 * 256 * (512 + 256) + 8 * 256)
    assert 2.5e6 < counts["total"] < 3.0e6
