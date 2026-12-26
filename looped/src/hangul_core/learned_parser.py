"""Learned Korean surface parser for HANGUL-CORE.

This module replaces the hand-written *lexical alias lookup* with small
character-level neural classifiers.  A minimal deterministic reader only splits
the structured prompt into slots (start phrase, rule phrases, query phrase);
the meaning of each Korean slot phrase is predicted by learned models.

It is deliberately a surface module: it is trained on the train split only and
its outputs are the same ``ParsedColorPrompt`` / ``ParsedBoxPrompt`` contracts
consumed by the unchanged reasoning cores, realizers and verifiers.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .box_task import BoxKnowledgePack, ParsedBoxPrompt
from .knowledge import KoreanKnowledgePack, ParsedColorPrompt


PAD_ID = 0
UNK_ID = 1


@dataclass(frozen=True)
class PromptSlots:
    task: str
    style: str
    start_phrase: str
    operation_phrases: tuple[str, ...]
    query_phrase: Optional[str]


def _after_colon(line: str) -> str:
    return line.split(":", 1)[1].strip()


def extract_prompt_slots(prompt: str, task: str) -> PromptSlots:
    """Split a known Korean task prompt into slot phrases without reading labels.

    This handles the structural templates of the benchmark (line endings,
    ``규칙:``/``묻기:`` markers and compact comma separation); it does not map
    any Korean operation word to a rule id.  That semantic mapping is done by
    the learned classifiers.
    """
    if task not in ("color_rewrite", "box_move", "color_branch", "number_mod10"):
        raise ValueError(f"unknown task: {task!r}")
    lines = [ln.strip() for ln in prompt.splitlines() if ln.strip()]
    if not lines:
        raise ValueError("empty prompt")
    compact = any(ln.startswith("규칙:") for ln in lines)
    if compact:
        try:
            start_line = next(ln for ln in lines if ln.startswith("시작:"))
            rule_line = next(ln for ln in lines if ln.startswith("규칙:"))
        except StopIteration as exc:
            raise ValueError("compact prompt missing 시작:/규칙: lines") from exc
        start_phrase = _after_colon(start_line)
        operation_phrases = tuple(
            part.strip() for part in _after_colon(rule_line).split(",") if part.strip()
        )
        query_phrase = None
        if task == "box_move":
            query_line = next((ln for ln in lines if ln.startswith("묻기:")), None)
            if query_line is None:
                raise ValueError("box compact prompt missing 묻기: line")
            query_phrase = _after_colon(query_line)
        style = "compact"
    else:
        if task in ("color_rewrite", "color_branch", "number_mod10"):
            if len(lines) < 4:
                raise ValueError("natural colour prompt is too short")
            start_phrase = lines[0]
            rule_line_index = next(
                (i for i, ln in enumerate(lines) if "아래 규칙" in ln), None
            )
            if rule_line_index is None:
                raise ValueError("natural prompt missing '아래 규칙' line")
            operation_phrases = tuple(
                ln.rstrip(".").strip() for ln in lines[rule_line_index + 1 : -1]
            )
            query_phrase = None
        else:
            if len(lines) < 5:
                raise ValueError("natural box prompt is too short")
            start_line = next((ln for ln in lines if ln.startswith("처음에는")), None)
            rule_line_index = next(
                (i for i, ln in enumerate(lines) if "아래 규칙" in ln), None
            )
            if start_line is None or rule_line_index is None:
                raise ValueError("natural box prompt missing start/rule lines")
            start_phrase = start_line
            operation_phrases = tuple(
                ln.rstrip(".").strip() for ln in lines[rule_line_index + 1 : -1]
            )
            query_phrase = lines[-1]
        style = "natural"
    if not operation_phrases:
        raise ValueError("prompt has no operation slot phrases")
    return PromptSlots(
        task=task,
        style=style,
        start_phrase=start_phrase,
        operation_phrases=operation_phrases,
        query_phrase=query_phrase,
    )


def build_char_vocab(texts: Sequence[str]) -> dict[str, int]:
    chars = sorted({ch for text in texts for ch in text})
    vocab = {"<pad>": PAD_ID, "<unk>": UNK_ID}
    for ch in chars:
        if ch not in vocab:
            vocab[ch] = len(vocab)
    return vocab


def encode_char_texts(
    texts: Sequence[str], vocab: dict[str, int]
) -> tuple[torch.Tensor, torch.Tensor]:
    max_len = max(1, max(len(text) for text in texts))
    ids = torch.full((len(texts), max_len), PAD_ID, dtype=torch.long)
    mask = torch.zeros((len(texts), max_len), dtype=torch.bool)
    for row, text in enumerate(texts):
        encoded = [vocab.get(ch, UNK_ID) for ch in text]
        if encoded:
            ids[row, : len(encoded)] = torch.tensor(encoded, dtype=torch.long)
            mask[row, : len(encoded)] = True
        else:
            mask[row, 0] = True
    return ids, mask


class CharPhraseClassifier(nn.Module):
    """Character n-gram CNN classifier for one Korean semantic slot."""

    def __init__(
        self,
        vocab_size: int,
        n_classes: int,
        *,
        embed_dim: int = 24,
        num_filters: int = 32,
        kernel_sizes: Sequence[int] = (2, 3, 4),
        dropout: float = 0.1,
    ):
        super().__init__()
        self.n_classes = int(n_classes)
        self.embed_dim = int(embed_dim)
        self.num_filters = int(num_filters)
        self.kernel_sizes = tuple(int(k) for k in kernel_sizes)
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD_ID)
        self.convs = nn.ModuleList(
            [nn.Conv1d(embed_dim, num_filters, k, padding=k - 1) for k in self.kernel_sizes]
        )
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(num_filters * len(self.kernel_sizes), n_classes)

    def forward(self, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x = self.embedding(ids).transpose(1, 2)  # [B, E, T]
        length = mask.shape[1]
        mask_f = mask.unsqueeze(1).float()
        denom = mask_f.sum(dim=-1).clamp_min(1.0)
        pooled = []
        for conv in self.convs:
            z = F.relu(conv(x))[..., :length] * mask_f
            pooled.append(z.sum(dim=-1) / denom)
        h = self.dropout(torch.cat(pooled, dim=-1))
        return self.head(h)


class LearnedKoreanPromptParser:
    MODEL_NAMES = ("color_start", "color_ops", "box_start", "box_ops", "box_query")
    BRANCH_MODEL_NAMES = ("branch_start", "branch_ops")
    NUMBER_MODEL_NAMES = ("number_start", "number_ops")

    def __init__(
        self,
        color_knowledge: KoreanKnowledgePack,
        box_knowledge: BoxKnowledgePack,
        *,
        vocab: dict[str, int],
        state_dicts: Optional[dict[str, dict[str, torch.Tensor]]] = None,
        device: str | torch.device = "cpu",
        model_config: Optional[dict[str, Any]] = None,
        branch_knowledge: Optional[KoreanKnowledgePack] = None,
        number_knowledge: Optional[KoreanKnowledgePack] = None,
    ):
        self.color_knowledge = color_knowledge
        self.box_knowledge = box_knowledge
        self.branch_knowledge = branch_knowledge
        self.number_knowledge = number_knowledge
        self.vocab = dict(vocab)
        self.device = torch.device(device)
        cfg = {
            "embed_dim": 24, "num_filters": 32, "kernel_sizes": [2, 3, 4], "dropout": 0.1
        }
        if model_config:
            cfg.update(model_config)
        self.model_config = cfg
        self.color_start = CharPhraseClassifier(
            len(self.vocab), color_knowledge.n_states, **cfg
        )
        self.color_ops = CharPhraseClassifier(
            len(self.vocab), color_knowledge.n_operations, **cfg
        )
        self.box_start = CharPhraseClassifier(len(self.vocab), box_knowledge.n_states, **cfg)
        self.box_ops = CharPhraseClassifier(
            len(self.vocab), box_knowledge.n_operations, **cfg
        )
        self.box_query = CharPhraseClassifier(
            len(self.vocab), len(box_knowledge.positions), **cfg
        )
        model_names = list(self.MODEL_NAMES)
        if branch_knowledge is not None:
            if branch_knowledge.task != "color_branch":
                raise ValueError("branch_knowledge must be a color_branch pack")
            self.branch_start = CharPhraseClassifier(
                len(self.vocab), branch_knowledge.n_states, **cfg
            )
            self.branch_ops = CharPhraseClassifier(
                len(self.vocab), branch_knowledge.n_operations, **cfg
            )
            model_names += list(self.BRANCH_MODEL_NAMES)
        if number_knowledge is not None:
            if number_knowledge.task != "number_mod10":
                raise ValueError("number_knowledge must be a number_mod10 pack")
            self.number_start = CharPhraseClassifier(
                len(self.vocab), number_knowledge.n_states, **cfg
            )
            self.number_ops = CharPhraseClassifier(
                len(self.vocab), number_knowledge.n_operations, **cfg
            )
            model_names += list(self.NUMBER_MODEL_NAMES)
        self.model_names = tuple(model_names)
        self.models = {name: getattr(self, name) for name in self.model_names}
        if state_dicts is not None:
            for name, state in state_dicts.items():
                if name not in self.models:
                    continue
                self.models[name].load_state_dict(state, strict=True)
        for model in self.models.values():
            model.to(self.device)

    @property
    def n_parameters(self) -> int:
        return int(sum(p.numel() for m in self.models.values() for p in m.parameters()))

    def _predict(self, model_name: str, phrases: Sequence[str]) -> list[int]:
        model = self.models[model_name]
        model.eval()
        ids, mask = encode_char_texts(phrases, self.vocab)
        ids, mask = ids.to(self.device), mask.to(self.device)
        with torch.inference_mode():
            return model(ids, mask).argmax(dim=-1).cpu().tolist()

    def parse_color_prompt(self, prompt: str) -> ParsedColorPrompt:
        slots = extract_prompt_slots(prompt, "color_rewrite")
        start = self._predict("color_start", [slots.start_phrase])[0]
        op_ids = tuple(self._predict("color_ops", list(slots.operation_phrases)))
        expected = self.color_knowledge.apply_sequence(start, op_ids)
        return ParsedColorPrompt(
            prompt=prompt,
            start_state_id=int(start),
            operation_ids=op_ids,
            expected_state_ids=expected,
            raw_operation_matches=slots.operation_phrases,
            style=slots.style,
        )

    def parse_box_prompt(self, prompt: str) -> ParsedBoxPrompt:
        slots = extract_prompt_slots(prompt, "box_move")
        if slots.query_phrase is None:
            raise ValueError("box parser expected a query phrase")
        start = self._predict("box_start", [slots.start_phrase])[0]
        op_ids = tuple(self._predict("box_ops", list(slots.operation_phrases)))
        query_id = self._predict("box_query", [slots.query_phrase])[0]
        expected = self.box_knowledge.apply_sequence(start, op_ids)
        query_position = self.box_knowledge.positions[int(query_id)]
        return ParsedBoxPrompt(
            prompt=prompt,
            start_state_id=int(start),
            operation_ids=op_ids,
            expected_state_ids=expected,
            query_position_id=int(query_id),
            query_position=query_position,
            expected_answer=self.box_knowledge.answer_for_state(
                expected[-1], int(query_id)
            ),
            raw_operation_matches=slots.operation_phrases,
            style=slots.style,
        )

    def parse_branch_prompt(self, prompt: str) -> ParsedColorPrompt:
        if self.branch_knowledge is None:
            raise ValueError("branch parser requested without branch_knowledge")
        if "branch_start" not in self.models or "branch_ops" not in self.models:
            raise ValueError("branch classifier heads were not constructed")
        slots = extract_prompt_slots(prompt, "color_branch")
        start = self._predict("branch_start", [slots.start_phrase])[0]
        op_ids = tuple(self._predict("branch_ops", list(slots.operation_phrases)))
        expected = self.branch_knowledge.apply_sequence(start, op_ids)
        return ParsedColorPrompt(
            prompt=prompt,
            start_state_id=int(start),
            operation_ids=op_ids,
            expected_state_ids=expected,
            raw_operation_matches=slots.operation_phrases,
            style=slots.style,
        )

    def parse_number_prompt(self, prompt: str) -> ParsedColorPrompt:
        if self.number_knowledge is None:
            raise ValueError("number parser requested without number_knowledge")
        if "number_start" not in self.models or "number_ops" not in self.models:
            raise ValueError("number classifier heads were not constructed")
        slots = extract_prompt_slots(prompt, "number_mod10")
        start = self._predict("number_start", [slots.start_phrase])[0]
        op_ids = tuple(self._predict("number_ops", list(slots.operation_phrases)))
        expected = self.number_knowledge.apply_sequence(start, op_ids)
        return ParsedColorPrompt(
            prompt=prompt,
            start_state_id=int(start),
            operation_ids=op_ids,
            expected_state_ids=expected,
            raw_operation_matches=slots.operation_phrases,
            style=slots.style,
        )

    def state_dicts(self) -> dict[str, dict[str, torch.Tensor]]:
        return {
            name: {k: v.detach().cpu() for k, v in model.state_dict().items()}
            for name, model in self.models.items()
        }

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "vocab": self.vocab,
                "model_config": self.model_config,
                "state_dicts": self.state_dicts(),
                "n_parameters": self.n_parameters,
            },
            path,
        )
        return path

    @classmethod
    def load(
        cls,
        path: str | Path,
        color_knowledge: KoreanKnowledgePack,
        box_knowledge: BoxKnowledgePack,
        *,
        device: str | torch.device = "cpu",
        branch_knowledge: Optional[KoreanKnowledgePack] = None,
        number_knowledge: Optional[KoreanKnowledgePack] = None,
    ) -> "LearnedKoreanPromptParser":
        payload = torch.load(path, map_location="cpu", weights_only=False)
        return cls(
            color_knowledge,
            box_knowledge,
            vocab=payload["vocab"],
            state_dicts=payload["state_dicts"],
            device=device,
            model_config=payload.get("model_config"),
            branch_knowledge=branch_knowledge,
            number_knowledge=number_knowledge,
        )


class LearnedColorKnowledgeProxy:
    """Make a learned parser look like color knowledge.parse_color_prompt."""

    def __init__(self, base: KoreanKnowledgePack, parser: LearnedKoreanPromptParser):
        self._base = base
        self._parser = parser

    def parse_color_prompt(self, prompt: str) -> ParsedColorPrompt:
        return self._parser.parse_color_prompt(prompt)

    def __getattr__(self, name: str):
        return getattr(self._base, name)


class LearnedBoxKnowledgeProxy:
    """Make a learned parser look like box knowledge.parse_box_prompt."""

    def __init__(self, base: BoxKnowledgePack, parser: LearnedKoreanPromptParser):
        self._base = base
        self._parser = parser

    def parse_box_prompt(self, prompt: str) -> ParsedBoxPrompt:
        return self._parser.parse_box_prompt(prompt)

    def __getattr__(self, name: str):
        return getattr(self._base, name)


class LearnedBranchKnowledgeProxy:
    """Make a learned branch parser look like KoreanKnowledgePack.parse_color_prompt."""

    def __init__(self, base: KoreanKnowledgePack, parser: LearnedKoreanPromptParser):
        self._base = base
        self._parser = parser

    def parse_color_prompt(self, prompt: str) -> ParsedColorPrompt:
        return self._parser.parse_branch_prompt(prompt)

    def __getattr__(self, name: str):
        return getattr(self._base, name)


class LearnedNumberKnowledgeProxy:
    """Make a learned number parser look like KoreanKnowledgePack.parse_color_prompt."""

    def __init__(self, base: KoreanKnowledgePack, parser: LearnedKoreanPromptParser):
        self._base = base
        self._parser = parser

    def parse_color_prompt(self, prompt: str) -> ParsedColorPrompt:
        return self._parser.parse_number_prompt(prompt)

    def __getattr__(self, name: str):
        return getattr(self._base, name)


__all__ = [
    "PromptSlots",
    "extract_prompt_slots",
    "build_char_vocab",
    "encode_char_texts",
    "CharPhraseClassifier",
    "LearnedKoreanPromptParser",
    "LearnedColorKnowledgeProxy",
    "LearnedBoxKnowledgeProxy",
    "LearnedBranchKnowledgeProxy",
    "LearnedNumberKnowledgeProxy",
]
