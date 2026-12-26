from pathlib import Path

import torch

from hangul_core.e78_learned_surface_eval import TRAIN_TEMPLATES, render_tagged
from hangul_core.learned_seven_state_parser import (
    CharBiGRUTagger, FAMILIES, LearnedSevenStateParser, LearnedSevenStatePrediction,
    _decode_tags,
)


def test_learned_parser_tag_render_decode_roundtrip():
    for family in FAMILIES:
        text, tags = render_tagged(
            TRAIN_TEMPLATES[3], family, (0, 1), (1, 2), 4, "규칙 " + family
        )
        assert len(text) == len(tags)
        assert _decode_tags(text, tags, family) == ((0, 1), (1, 2), 4)


def test_saved_learned_parser_checkpoint_loads():
    path = Path("results/hangul_core/e78_learned_surface/summary.pt")
    assert path.exists()
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = CharBiGRUTagger(len(ck["vocab"]), embed_dim=24, hidden=48)
    model.load_state_dict(ck["state_dict"])
    parser = LearnedSevenStateParser(ck["vocab"], model)
    pred = parser.predict("일차 규칙 예시: 영→일, 일→이. 질문: 사 다음은?")
    assert pred is None or isinstance(pred, LearnedSevenStatePrediction)
