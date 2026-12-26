from types import SimpleNamespace

import torch

from ecore_lite.korean_pilot import (
    compact_prompt,
    build_korean_pilot_data,
    to_compact_example,
)
from ecore_lite.korean_task import (
    OOD_LENGTHS,
    TRAIN_LENGTHS,
    collate_supervised,
    encode_supervised,
)
from ecore_lite.korean_tokenization import SPECIAL_TOKEN_IDS
from ecore_lite.train_ko_pilot import (
    _answer_token_indices,
    build_pilot_model,
    evaluate_free_generation,
    evaluate_teacher_forced,
    generate_greedy,
    sequence_logits,
)


def _small_data(tokenizer="bpe", benchmark="color_rewrite"):
    return build_korean_pilot_data(
        benchmark=benchmark,
        tokenizer_kind=tokenizer,
        train_per_length=3,
        eval_per_answer=1,
        bpe_vocab_size=500,
    )


def test_compact_prompt_preserves_semantics_and_uses_korean_labels():
    data = _small_data()
    example = data.train[0]
    rebuilt = to_compact_example(example)
    assert rebuilt.state_trace == example.state_trace
    assert rebuilt.answer == example.answer
    assert rebuilt.completion == example.completion
    assert rebuilt.text == rebuilt.prompt + rebuilt.completion
    assert "시작:" in rebuilt.prompt and "규칙:" in rebuilt.prompt
    assert "마지막 색은?" in rebuilt.prompt
    assert "→" in rebuilt.completion and "<생각>" in rebuilt.completion
    assert compact_prompt(example) == example.prompt


def test_pilot_data_splits_are_disjoint_on_length_and_unseen_ood():
    data = _small_data(tokenizer="syllable")
    assert sorted({e.length for e in data.train}) == list(TRAIN_LENGTHS)
    assert sorted({e.length for e in data.ood_eval}) == list(OOD_LENGTHS)
    assert data.stats["prompt_overlap"]["train_ood"] == 0
    assert data.stats["prompt_overlap"]["id_ood"] == 0
    assert data.stats["splits"]["ood_eval"]["answer_distribution"] == {
        "노랑": 4,
        "빨강": 4,
        "파랑": 4,
    }
    # The tokenizer was fitted on compact train text only; every token in OOD
    # also occurs in train for this closed-lexicon colour task.
    assert all(
        token in data.tokenizer.seen_ids or token in SPECIAL_TOKEN_IDS
        for enc in data.ood_encoded
        for token in enc.input_ids
    )


def test_completion_only_mask_and_answer_span_indices():
    data = _small_data(tokenizer="bpe")
    for example, enc in list(zip(data.train, data.train_encoded))[:20]:
        assert all(not flag for flag in enc.loss_mask[: enc.prompt_len])
        assert all(flag for flag in enc.loss_mask[enc.prompt_len :])
        answer_indices = _answer_token_indices(data.tokenizer, example.completion)
        assert len(answer_indices) >= 1
        # Offsets refer to completion-only tokens; EOS is not part of that list.
        answer_text = example.completion[
            example.completion.rindex("<답>") + 3 : example.completion.rindex("</답>")
        ]
        tok = data.tokenizer.encode_with_offsets(example.completion)
        assert data.tokenizer.decode([tok.ids[i] for i in answer_indices]) == answer_text
    batch = collate_supervised(data.train_encoded[:4], pad_token_id=data.tokenizer.pad_token_id)
    assert batch.input_ids.shape == batch.labels.shape == batch.loss_mask.shape
    assert int((batch.loss_mask.sum())) == sum(
        len(x.completion_ids) for x in data.train_encoded[:4]
    )


def test_sequence_logits_teacher_forced_and_free_generation_smoke():
    data = _small_data()
    args = SimpleNamespace(
        arch="rlt", d_model=16, n_heads=2, d_ff=32, max_pos=160,
        gate_bias_init=0.0, init_scale=1.0, state_norm_mode="none",
        ffn_depth=2,
    )
    torch.manual_seed(0)
    model = build_pilot_model(args, data.tokenizer.vocab_size, data.tokenizer.pad_token_id)
    enc = data.train_encoded[0]
    batch = collate_supervised([enc], pad_token_id=data.tokenizer.pad_token_id)
    logits = sequence_logits(model, batch.input_ids)
    assert logits.shape == (1, batch.max_len, data.tokenizer.vocab_size)
    tf = evaluate_teacher_forced(
        model, data.train[:2], data.train_encoded[:2], data.tokenizer, batch_size=2
    )
    assert tf["overall"]["n"] == 2
    assert 0.0 <= tf["overall"]["answer_accuracy"] <= 1.0
    assert tf["overall"]["format_rate"] <= tf["overall"]["answer_accuracy"] + 1e-9
    gen_ids = generate_greedy(
        model,
        [enc.prompt_ids],
        data.tokenizer,
        max_new_tokens=2,
        batch_size=1,
    )
    assert len(gen_ids) == 1 and len(gen_ids[0]) <= 2
    free = evaluate_free_generation(
        model,
        data.train[:2],
        data.train_encoded[:2],
        data.tokenizer,
        examples_per_length=1,
        batch_size=2,
    )
    assert free["overall"]["n"] >= 1


def test_ffn_builder_matches_output_shape_with_language_vocab():
    data = _small_data()
    args = SimpleNamespace(
        arch="ffn", d_model=16, n_heads=2, d_ff=32, max_pos=160,
        gate_bias_init=0.0, init_scale=1.0, state_norm_mode="none", ffn_depth=2,
    )
    model = build_pilot_model(args, data.tokenizer.vocab_size, data.tokenizer.pad_token_id)
    ids = collate_supervised(
        data.train_encoded[:1], pad_token_id=data.tokenizer.pad_token_id
    ).input_ids
    assert sequence_logits(model, ids).shape == (
        1, ids.shape[1], data.tokenizer.vocab_size
    )
