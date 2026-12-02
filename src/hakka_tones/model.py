"""BiLSTM tone tagger with a switchable output head (the CRF-vs-softmax experiment).

  syllable embedding      (128) ┐
  character CNN            (64) ├─ concat (216) → 2-layer BiLSTM (256 per direction) → emission layer (6 tags)
  word-position embedding  (16) │                                       ├─ softmax head: cross-entropy per syllable
  capitalization embedding  (8) ┘                                       └─ CRF head: hakka_tones.crf.CRF
The word position (single / begin / inside / end of a hyphen-joined word) tells the model which syllables
form one word, the information the word-lookup and linear-CRF baselines rely on.
Both heads are trained on every real token, X included (X is an easy, input-determined tag);
only Hakka syllables are scored by hakka_tones.evaluate.
"""
import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from hakka_tones.crf import CRF
from hakka_tones.loader import NUM_WORD_POS, PAD, UNK


class CharCNN(nn.Module):
    """Characters of each syllable -> one vector: embed, width-3 convolution, max over characters."""

    def __init__(self, num_chars, char_dim=32, out_dim=64, width=3):
        super().__init__()
        self.embed = nn.Embedding(num_chars, char_dim, padding_idx=PAD)
        self.conv = nn.Conv1d(char_dim, out_dim, kernel_size=width, padding=width // 2)

    def forward(self, chars):                                   # (B, T, C)
        B, T, C = chars.shape
        x = self.embed(chars.view(B * T, C)).transpose(1, 2)    # (B*T, char_dim, C)
        h = F.relu(self.conv(x))                                # (B*T, out_dim, C)
        pad = (chars.view(B * T, 1, C) == PAD)
        h = h.masked_fill(pad, float("-inf")).max(dim=2).values # max over real characters only
        h = h.masked_fill(torch.isinf(h), 0.0)                  # padding syllables have no characters
        return h.view(B, T, -1)


class Tagger(nn.Module):
    def __init__(self, num_syllables, num_chars, num_tags, head="crf", syllable_dim=128, char_dim=32,
                 char_out=64, word_pos_dim=16, caps_dim=8, hidden=256, layers=2, dropout=0.3, word_dropout=0.0):
        super().__init__()
        if head not in ("crf", "softmax"):
            raise ValueError(f"head must be 'crf' or 'softmax', not {head!r}")
        self.head = head
        self.word_dropout = word_dropout
        self.syllable_embed = nn.Embedding(num_syllables, syllable_dim, padding_idx=PAD)
        self.char_cnn = CharCNN(num_chars, char_dim, char_out)
        self.word_pos_embed = nn.Embedding(NUM_WORD_POS, word_pos_dim, padding_idx=PAD)
        self.caps_embed = nn.Embedding(2, caps_dim)
        self.dropout = nn.Dropout(dropout)
        self.lstm = nn.LSTM(syllable_dim + char_out + word_pos_dim + caps_dim, hidden, num_layers=layers, bidirectional=True,
                            batch_first=True, dropout=dropout if layers > 1 else 0.0)
        self.emission = nn.Linear(2 * hidden, num_tags)
        self.crf = CRF(num_tags) if head == "crf" else None

    def emissions(self, batch):
        """(B, T, num_tags) per-syllable tag scores from the BiLSTM."""
        syllables = batch["syllables"]
        if self.training and self.word_dropout > 0:
            # Word dropout: hide some syllable ids behind <unk> so the model also learns to rely on
            # characters and context, the only cues it has for syllables never seen in training.
            drop = (torch.rand(syllables.shape, device=syllables.device) < self.word_dropout) & batch["mask"]
            syllables = syllables.masked_fill(drop, UNK)
        x = torch.cat([self.syllable_embed(syllables), self.char_cnn(batch["chars"]),
                       self.word_pos_embed(batch["word_pos"]), self.caps_embed(batch["caps"])], dim=-1)
        x = self.dropout(x)
        lengths = batch["mask"].sum(1).cpu()
        packed = pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
        out, _ = self.lstm(packed)  # packing: padding never enters the LSTM, in either direction
        out, _ = pad_packed_sequence(out, batch_first=True, total_length=x.shape[1])
        return self.emission(self.dropout(out))

    def loss(self, batch):
        em = self.emissions(batch)
        if self.head == "crf":
            return self.crf(em, batch["tags"], batch["mask"])
        mask = batch["mask"]
        return F.cross_entropy(em[mask], batch["tags"][mask])

    @torch.no_grad()
    def predict(self, batch):
        """List of B tag-id lists, each the sentence's real length."""
        em = self.emissions(batch)
        if self.head == "crf":
            return self.crf.viterbi_decode(em, batch["mask"])
        best = em.argmax(-1).tolist()
        return [row[:n] for row, n in zip(best, batch["mask"].sum(1).tolist())]

    def parameter_counts(self):
        """Parameters per component, for the report's parameter table."""
        groups = {"syllable embedding": self.syllable_embed, "char embedding": self.char_cnn.embed,
                  "char CNN": self.char_cnn.conv, "word-position embedding": self.word_pos_embed,
                  "capitalization embedding": self.caps_embed, "emission layer": self.emission}
        counts = {name: sum(p.numel() for p in m.parameters()) for name, m in groups.items()}
        for layer in range(self.lstm.num_layers):
            counts[f"BiLSTM layer {layer + 1}"] = sum(p.numel() for n, p in self.lstm.named_parameters()
                                                     if f"_l{layer}" in n)
        if self.crf is not None:
            counts["CRF"] = sum(p.numel() for p in self.crf.parameters())
        counts["total"] = sum(p.numel() for p in self.parameters())
        return counts

    def gradient_norms(self):
        """L2 norm of the gradient per component (call after backward): the vanishing-gradient diagnostic."""
        groups = {"syllable_embed": list(self.syllable_embed.parameters()),
                  "char_cnn": list(self.char_cnn.parameters()),
                  "word_features": [*self.word_pos_embed.parameters(), *self.caps_embed.parameters()],
                  "emission": list(self.emission.parameters())}
        for layer in range(self.lstm.num_layers):
            groups[f"lstm_l{layer}"] = [p for n, p in self.lstm.named_parameters() if f"_l{layer}" in n]
        if self.crf is not None:
            groups["crf"] = list(self.crf.parameters())
        norms = {}
        for name, params in groups.items():
            grads = [p.grad.norm() ** 2 for p in params if p.grad is not None]
            norms[name] = torch.stack(grads).sum().sqrt().item() if grads else 0.0
        return norms
