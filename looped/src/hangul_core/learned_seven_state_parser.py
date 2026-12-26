"""E78: small character-level learned Korean surface parser for 7-state rules.

Input: a Korean prompt (four families: affine/d7/program/toolseq).
Output: family + two ordered (before, after) example spans + one query state.
The tagger learns which state-name characters play BEFORE / AFTER / QUERY
roles; no regex is used at inference time.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from .learned_parser import PAD_ID, UNK_ID, encode_char_texts


FAMILIES = ("affine", "d7", "program", "toolseq")
FAMILY_TO_ID = {f: i for i, f in enumerate(FAMILIES)}
TAGS = ("O", "B_BEFORE", "I_BEFORE", "B_AFTER", "I_AFTER", "B_QUERY", "I_QUERY")
TAG_TO_ID = {t: i for i, t in enumerate(TAGS)}
NUM_NAMES = ("영", "일", "이", "삼", "사", "오", "육")
D7_NAMES = ("해", "달", "별", "구름", "비", "눈", "바람")
_NAMES = {"affine": NUM_NAMES, "program": NUM_NAMES, "toolseq": NUM_NAMES, "d7": D7_NAMES}


@dataclass
class LearnedSevenStatePrediction:
    family: str
    before: tuple[int, ...]
    after: tuple[int, ...]
    query: int
    confidence: float


class CharBiGRUTagger(nn.Module):
    def __init__(self, vocab_size: int, *, embed_dim: int = 24, hidden: int = 48,
                 dropout: float = 0.15):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD_ID)
        self.gru = nn.GRU(embed_dim, hidden, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(dropout)
        self.tag_head = nn.Linear(hidden * 2, len(TAGS))
        self.family_head = nn.Linear(hidden * 2, len(FAMILIES))

    def forward(self, ids: torch.Tensor, mask: torch.Tensor):
        h, _ = self.gru(self.embedding(ids))
        tag_logits = self.tag_head(self.dropout(h))
        m = mask.unsqueeze(-1).float()
        pooled = (h * m).sum(dim=1) / m.sum(dim=1).clamp_min(1.0)
        fam_logits = self.family_head(self.dropout(pooled))
        return tag_logits, fam_logits


def _decode_tags(text: str, tag_ids, family: str):
    """Decode role spans from per-character tags; return (before, after, query) or None."""
    names = _NAMES[family]
    name_to_id = {n: i for i, n in enumerate(names)}
    role_by_id = {
        TAG_TO_ID["B_BEFORE"]: "before", TAG_TO_ID["I_BEFORE"]: "before",
        TAG_TO_ID["B_AFTER"]: "after", TAG_TO_ID["I_AFTER"]: "after",
        TAG_TO_ID["B_QUERY"]: "query", TAG_TO_ID["I_QUERY"]: "query",
    }
    spans = {"before": [], "after": [], "query": []}
    i = 0
    while i < len(tag_ids):
        tag = int(tag_ids[i])
        if tag == TAG_TO_ID["O"]:
            i += 1
            continue
        if tag not in role_by_id:
            return None
        role = role_by_id[tag]
        if not TAGS[tag].startswith("B_"):
            return None  # an orphan I_* tag is not a valid span
        j = i + 1
        expected_i = TAG_TO_ID["I_" + role.upper()]
        while j < len(tag_ids) and int(tag_ids[j]) == expected_i:
            j += 1
        span = text[i:j]
        if span not in name_to_id:
            return None
        spans[role].append(name_to_id[span])
        i = j
    if len(spans["before"]) == 0 or len(spans["before"]) != len(spans["after"]):
        return None
    if len(spans["query"]) != 1:
        return None
    return tuple(spans["before"]), tuple(spans["after"]), spans["query"][0]


class LearnedSevenStateParser:
    def __init__(self, vocab: dict[str, int], model: CharBiGRUTagger,
                 device: str | torch.device = "cpu"):
        self.vocab = dict(vocab)
        self.model = model
        self.device = torch.device(device)

    @torch.inference_mode()
    def predict(self, text: str, threshold: float = 0.0):
        self.model.eval()
        ids, mask = encode_char_texts([text], self.vocab)
        ids, mask = ids.to(self.device), mask.to(self.device)
        tag_logits, fam_logits = self.model(ids, mask)
        fam_prob = torch.softmax(fam_logits, dim=-1)[0]
        conf, fam_id = fam_prob.max(dim=0)
        if float(conf) < threshold:
            return None
        family = FAMILIES[int(fam_id)]
        tags = tag_logits[0].argmax(dim=-1).tolist()[:len(text)]
        decoded = _decode_tags(text, tags, family)
        if decoded is None:
            return None
        before, after, query = decoded
        return LearnedSevenStatePrediction(family, before, after, query, float(conf))


__all__ = [
    "FAMILIES", "FAMILY_TO_ID", "TAGS", "TAG_TO_ID", "NUM_NAMES", "D7_NAMES",
    "LearnedSevenStatePrediction", "CharBiGRUTagger", "LearnedSevenStateParser",
]
