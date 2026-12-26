from pathlib import Path

import torch

from hangul_core.box_data import load_box_benchmark
from hangul_core.box_task import load_box_knowledge
from hangul_core.branch_data import load_branch_benchmark
from hangul_core.data import load_color_benchmark
from hangul_core.knowledge import load_knowledge
from hangul_core.learned_parser import (
    CharPhraseClassifier,
    LearnedKoreanPromptParser,
    build_char_vocab,
    encode_char_texts,
    extract_prompt_slots,
)
from hangul_core.number_data import load_number_benchmark


ROOT = Path(__file__).resolve().parents[1]


def test_prompt_slot_extraction_for_both_tasks_and_styles():
    for task, loader in (
        ("color_rewrite", load_color_benchmark),
        ("box_move", load_box_benchmark),
    ):
        for style in ("natural", "compact"):
            bm = loader(style=style, train_per_length=2, eval_per_answer=1)
            examples = [bm.train[0], bm.train[-1], bm.id_eval[0], bm.ood_eval[0]]
            for example in examples:
                slots = extract_prompt_slots(example.prompt, task)
                assert slots.style == style
                assert len(slots.operation_phrases) == example.length
                assert slots.start_phrase
                if task == "box_move":
                    assert slots.query_phrase is not None
                    assert example.query in slots.query_phrase
                else:
                    assert slots.query_phrase is None


def test_character_vocab_mask_and_classifier_shape():
    vocab = build_char_vocab(["빨강과 파랑을 맞바꿔", "다음 색"])
    ids, mask = encode_char_texts(["빨강", "다음 색으로"], vocab)
    assert ids.shape == mask.shape
    assert ids.shape == (2, 6)
    assert int(mask.sum()) == 2 + 6
    assert int(ids[0, 0]) == vocab["빨"]
    assert int(ids[1, 5]) == 1  # newly seen syllable -> UNK
    model = CharPhraseClassifier(len(vocab), 5)
    logits = model(ids, mask)
    assert logits.shape == (2, 5)
    assert torch.isfinite(logits).all()
    logits.sum().backward()
    assert model.head.weight.grad is not None


def test_untrained_learned_parser_returns_same_structured_contract():
    color_knowledge = load_knowledge(ROOT / "knowledge" / "ko_color_v1.json")
    box_knowledge = load_box_knowledge(ROOT / "knowledge" / "ko_box_v1.json")
    bm = load_color_benchmark(style="compact", train_per_length=2, eval_per_answer=1)
    bm_box = load_box_benchmark(style="compact", train_per_length=2, eval_per_answer=1)
    vocab = build_char_vocab([e.prompt for e in bm.train + bm_box.train])
    parser = LearnedKoreanPromptParser(color_knowledge, box_knowledge, vocab=vocab)
    parsed = parser.parse_color_prompt(bm.ood_eval[0].prompt)
    assert len(parsed.operation_ids) == bm.ood_eval[0].length
    assert parsed.expected_state_ids == color_knowledge.apply_sequence(
        parsed.start_state_id, parsed.operation_ids
    )
    parsed_box = parser.parse_box_prompt(bm_box.ood_eval[0].prompt)
    assert len(parsed_box.operation_ids) == bm_box.ood_eval[0].length
    assert parsed_box.expected_answer == box_knowledge.answer_for_state(
        parsed_box.expected_state_ids[-1], parsed_box.query_position_id
    )


def test_learned_parser_can_construct_branch_heads_and_read_branch_slots():
    color_knowledge = load_knowledge(ROOT / "knowledge" / "ko_color_v1.json")
    box_knowledge = load_box_knowledge(ROOT / "knowledge" / "ko_box_v1.json")
    branch_knowledge = load_knowledge(ROOT / "knowledge" / "ko_branch_v1.json")
    for style in ("natural", "compact"):
        example = load_branch_benchmark(style=style).ood_eval[0]
        slots = extract_prompt_slots(example.prompt, "color_branch")
        assert slots.style == style
        assert len(slots.operation_phrases) == example.length
    vocab = build_char_vocab([e.prompt for e in load_branch_benchmark().train])
    parser = LearnedKoreanPromptParser(
        color_knowledge, box_knowledge, branch_knowledge=branch_knowledge, vocab=vocab
    )
    assert "branch_start" in parser.models and "branch_ops" in parser.models
    example = load_branch_benchmark(style="compact").ood_eval[0]
    parsed = parser.parse_branch_prompt(example.prompt)
    assert len(parsed.operation_ids) == example.length
    assert parsed.expected_state_ids == branch_knowledge.apply_sequence(
        parsed.start_state_id, parsed.operation_ids
    )


def test_learned_parser_can_construct_number_heads_and_read_number_slots():
    color_knowledge = load_knowledge(ROOT / "knowledge" / "ko_color_v1.json")
    box_knowledge = load_box_knowledge(ROOT / "knowledge" / "ko_box_v1.json")
    number_knowledge = load_knowledge(ROOT / "knowledge" / "ko_number_v1.json")
    for style in ("natural", "compact"):
        example = load_number_benchmark(style=style).ood_eval[0]
        slots = extract_prompt_slots(example.prompt, "number_mod10")
        assert slots.style == style
        assert len(slots.operation_phrases) == example.length
    vocab = build_char_vocab([e.prompt for e in load_number_benchmark().train])
    parser = LearnedKoreanPromptParser(
        color_knowledge, box_knowledge, number_knowledge=number_knowledge, vocab=vocab
    )
    assert "number_start" in parser.models and "number_ops" in parser.models
    example = load_number_benchmark(style="compact").ood_eval[0]
    parsed = parser.parse_number_prompt(example.prompt)
    assert len(parsed.operation_ids) == example.length
    assert parsed.expected_state_ids == number_knowledge.apply_sequence(
        parsed.start_state_id, parsed.operation_ids
    )
