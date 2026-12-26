"""CPU-only tests for the Korean Phase-2 tokenizer/task prototype.

Run with the project ROCm venv, but no GPU is used here::

    .venv-rocm\\Scripts\\python.exe -m pytest -q tests\\test_korean_pilot.py
"""
from __future__ import annotations

import itertools
import json
import unicodedata
from collections import Counter

import pytest
import torch

from ecore_lite.korean_task import (
    ANSWER_CLOSE,
    ANSWER_OPEN,
    ARROW,
    BENCHMARKS,
    BOX_OPERATIONS,
    COLORS,
    COLOR_OPERATIONS,
    IGNORE_INDEX,
    OBJECTS,
    OOD_LENGTHS,
    OOV_STRESS_TEXTS,
    POSITIONS,
    THOUGHT_CLOSE,
    THOUGHT_OPEN,
    TRAIN_LENGTHS,
    CompletionFormatError,
    KoreanSupervisedCollator,
    apply_box_rule,
    apply_color_rule,
    answer_distribution,
    batch_encode_supervised,
    build_pilot_dataset,
    chance_accuracy,
    collate_supervised,
    encode_supervised,
    parse_completion,
    verify_completion,
)
from ecore_lite.korean_tokenization import (
    BPETokenizer,
    EOS_TOKEN_ID,
    PAD_TOKEN_ID,
    UNK_TOKEN_ID,
    JamoTokenizer,
    build_pilot_tokenizers,
)
import ecore_lite.korean_tokenization as kt


@pytest.fixture(scope="session")
def dataset():
    return build_pilot_dataset()


@pytest.fixture(scope="session")
def tokenizers(dataset):
    return build_pilot_tokenizers(dataset.train_texts())


def _mixed_samples(dataset):
    """A small set covering both tasks, train/OOD, short/long lengths."""

    return [
        next(
            e
            for e in dataset.train
            if e.benchmark == "color_rewrite" and e.length == 1
        ),
        next(
            e
            for e in dataset.train
            if e.benchmark == "color_rewrite" and e.length == 8
        ),
        next(
            e
            for e in dataset.train
            if e.benchmark == "box_move" and e.length == 4
        ),
        dataset.filter(split="ood", benchmark="color_rewrite", length=9)[0],
        dataset.filter(split="ood", benchmark="box_move", length=16)[0],
    ]


def _completion_from(trace, answer):
    return (
        THOUGHT_OPEN
        + ARROW.join(trace)
        + THOUGHT_CLOSE
        + ANSWER_OPEN
        + answer
        + ANSWER_CLOSE
    )


# ---------------------------------------------------------------------------
# Dataset shape, length protocol, snapshot
# ---------------------------------------------------------------------------
def test_default_dataset_snapshot_and_train_ood_lengths(dataset):
    assert len(dataset.train) == 735
    assert len(dataset.ood) == 384
    assert TRAIN_LENGTHS == tuple(range(1, 9))
    assert OOD_LENGTHS == (9, 10, 12, 16)
    assert {e.length for e in dataset.train} == set(TRAIN_LENGTHS)
    assert {e.length for e in dataset.ood} == set(OOD_LENGTHS)
    assert dataset.examples == dataset.train + dataset.ood

    counts = Counter((e.split, e.benchmark, e.length) for e in dataset.examples)
    # Colour length 1 has only 15 unique prompts in total; that is intentional.
    assert counts[("train", "color_rewrite", 1)] == 15
    for benchmark in BENCHMARKS:
        for length in TRAIN_LENGTHS:
            expected = 15 if (benchmark, length) == ("color_rewrite", 1) else 48
            assert counts[("train", benchmark, length)] == expected
        for length in OOD_LENGTHS:
            assert counts[("ood", benchmark, length)] == 48

    for example in dataset.examples:
        assert example.split in {"train", "ood"}
        assert example.id.startswith(example.split + "/")
        assert len(example.operations) == example.length
        assert len(example.state_trace) == example.length + 1
        assert example.text == example.prompt + example.completion
        assert example.prompt_char_len == len(example.prompt)
        assert example.completion_start == len(example.prompt)

    assert len(dataset.filter(split="ood", benchmark="box_move", length=16)) == 48
    assert len(dataset.filter(split="train", length=3)) == 96


def test_tokenizer_budget_snapshot(dataset, tokenizers):
    assert list(tokenizers) == ["syllable", "jamo", "bpe"]
    assert [tokenizers[k].kind for k in tokenizers] == ["syllable", "jamo", "bpe"]
    assert [tokenizers[k].vocab_size for k in tokenizers] == [87, 57, 457]
    assert [len(tokenizers[k].seen_ids) for k in tokenizers] == [83, 53, 66]
    bpe_info = tokenizers["bpe"].vocab_info()
    assert bpe_info["byte_level"] is True
    assert bpe_info["requested_vocab_size"] == 800
    assert bpe_info["n_training_texts"] == len(dataset.train)
    assert tokenizers["syllable"].vocab_info()["n_content_tokens"] == 83
    assert tokenizers["jamo"].vocab_info()["split_compound_finals"] is True


# ---------------------------------------------------------------------------
# Tokenizer interface and round trips
# ---------------------------------------------------------------------------
def test_tokenizer_interface_vocab_and_special_tokens(tokenizers):
    for key, tokenizer in tokenizers.items():
        info = tokenizer.vocab_info()
        json.dumps(info, ensure_ascii=False)
        assert info["name"] == tokenizer.name
        assert info["kind"] == tokenizer.kind == key
        assert info["vocab_size"] == tokenizer.vocab_size == len(tokenizer.vocab)
        assert len(set(tokenizer.vocab.values())) == tokenizer.vocab_size
        assert info["n_special_tokens"] == 4
        assert (
            tokenizer.pad_token_id,
            tokenizer.unk_token_id,
            tokenizer.bos_token_id,
            tokenizer.eos_token_id,
        ) == (PAD_TOKEN_ID, UNK_TOKEN_ID, 2, EOS_TOKEN_ID)
        assert [tokenizer.id_to_piece(i) for i in range(4)] == [
            "<pad>",
            "<unk>",
            "<bos>",
            "<eos>",
        ]
        for token_id in range(tokenizer.vocab_size):
            assert tokenizer.vocab[tokenizer.id_to_piece(token_id)] == token_id
        assert tokenizer.seen_ids <= set(range(4, tokenizer.vocab_size))
        with pytest.raises(ValueError):
            tokenizer.id_to_piece(tokenizer.vocab_size)


@pytest.mark.parametrize("key", ["syllable", "jamo", "bpe"])
def test_roundtrip_train_ood_and_offsets_shape(key, dataset, tokenizers):
    tokenizer = tokenizers[key]
    for example in _mixed_samples(dataset):
        ids = tokenizer.encode(example.text)
        assert isinstance(ids, list) and all(isinstance(i, int) for i in ids)
        encoded = tokenizer.encode_with_offsets(example.text)
        assert encoded.ids == tuple(ids)
        assert len(encoded.ids) == len(encoded.pieces) == len(encoded.offsets)
        assert len(encoded) == len(ids) > 0
        for piece in encoded.pieces:
            assert isinstance(piece, str)
        for start, end in encoded.offsets:
            assert 0 <= start <= end <= len(example.text)
        assert tokenizer.decode(ids) == example.text


def test_syllable_roundtrip_unk_and_exact_offsets(tokenizers):
    tokenizer = tokenizers["syllable"]
    text = "시작 색은 빨강이야."
    encoded = tokenizer.encode_with_offsets(text)
    assert encoded.ids == tuple(tokenizer.encode(text))
    assert len(encoded.ids) == len(text)
    assert encoded.pieces == tuple(text)
    assert encoded.offsets == tuple((i, i + 1) for i in range(len(text)))
    assert tokenizer.decode(tokenizer.encode(text)) == text
    assert "뷁" not in tokenizer.vocab
    assert tokenizer.encode("뷁") == [UNK_TOKEN_ID]
    assert tokenizer.decode([UNK_TOKEN_ID]) == "\ufffd"
    assert tokenizer.decode([UNK_TOKEN_ID], skip_special_tokens=False) == "<unk>"
    assert tokenizer.decode([PAD_TOKEN_ID, tokenizer.encode("빨")[0], EOS_TOKEN_ID]) == "빨"


def test_jamo_compound_final_handling(tokenizers):
    table = kt._COMPOUND_FINAL_EXPANSION
    assert len(table) == 11
    for cluster, (first, second) in table.items():
        syllable = unicodedata.normalize("NFC", "\u1100\u1161" + cluster)
        assert len(syllable) == 1
        split = kt.decompose_jamo(syllable, split_compound_finals=True)
        assert split == "\u1100\u1161" + first + second
        assert len(split) == 4
        assert kt.compose_jamo(split, split_compound_finals=True) == syllable
        raw = kt.decompose_jamo(syllable, split_compound_finals=False)
        assert raw == unicodedata.normalize("NFD", syllable)
        assert len(raw) == 3
        assert kt.compose_jamo(raw, split_compound_finals=False) == syllable

    tokenizer = tokenizers["jamo"]
    ids = tokenizer.encode("닭")
    assert len(ids) == 4
    assert [tokenizer.id_to_piece(i) for i in ids] == ["ᄃ", "ᅡ", "ᆯ", "ᆨ"]
    assert tokenizer.decode(ids) == "닭"
    assert kt.decompose_jamo("닭", split_compound_finals=False) == "\u1103\u1161\u11b0"

    raw_tokenizer = JamoTokenizer.from_texts(
        ["닭 닭 값"], split_compound_finals=False, name="jamo-nfd"
    )
    assert raw_tokenizer.vocab_info()["split_compound_finals"] is False
    assert len(raw_tokenizer.encode("닭")) == 3
    assert raw_tokenizer.decode(raw_tokenizer.encode("닭")) == "닭"
    assert raw_tokenizer.decode(raw_tokenizer.encode("닭 값")) == "닭 값"


def test_bpe_byte_level_roundtrips_arbitrary_text_and_char_variant(dataset, tokenizers):
    bpe = tokenizers["bpe"]
    assert bpe.byte_level is True
    assert bpe.vocab_info()["byte_level"] is True
    stress = list(OOV_STRESS_TEXTS) + ["완전히 새로운 문장: 뷁뷁뷁 🙂"]
    for text in stress:
        ids = bpe.encode(text)
        assert UNK_TOKEN_ID not in ids
        assert bpe.decode(ids) == text
        assert any(i not in bpe.seen_ids for i in ids)

    # Optional character-level BPE: lossless on its training alphabet, UNK outside.
    texts = list(dataset.train_texts())[:24]
    alphabet = sorted(set("".join(texts)))
    char_bpe = BPETokenizer.from_texts(
        texts,
        vocab_size=len(alphabet) + 4 + 12,
        min_frequency=1,
        byte_level=False,
        name="bpe-char-test",
    )
    assert char_bpe.byte_level is False
    assert char_bpe.kind == "bpe"
    assert char_bpe.decode(char_bpe.encode(texts[0])) == texts[0]
    assert UNK_TOKEN_ID in char_bpe.encode("뷁")
    assert "뷁" not in char_bpe.vocab
    assert char_bpe.decode(char_bpe.encode(texts[0] + " 뷁")) != texts[0] + " 뷁"


# ---------------------------------------------------------------------------
# Task semantics, verification, answer parsing
# ---------------------------------------------------------------------------
def test_operation_tables_define_bijections():
    from ecore_lite import korean_task

    assert len(COLOR_OPERATIONS) == 5 and len(BOX_OPERATIONS) == 5
    for mapping in korean_task.COLOR_RULES.values():
        assert sorted(mapping) == [0, 1, 2]
    for rule in COLOR_OPERATIONS:
        inverse = korean_task.COLOR_INVERSE_RULES[rule]
        for start in range(3):
            assert inverse[korean_task.COLOR_RULES[rule][start]] == start

    states = list(itertools.permutations(OBJECTS))
    assert len(states) == 6
    for rule in BOX_OPERATIONS:
        images = {apply_box_rule(state, rule) for state in states}
        assert images == set(states)
        assert all(sorted(image) == sorted(OBJECTS) for image in images)


def test_every_example_replays_to_its_gold_trace_and_answer(dataset):
    for example in dataset.examples:
        assert len(example.operations) == example.length
        if example.benchmark == "color_rewrite":
            state = example.start_state
            trace = [state]
            for rule in example.operations:
                assert rule in COLOR_OPERATIONS
                state = apply_color_rule(state, rule)
                trace.append(state)
            assert tuple(trace) == example.state_trace
            assert example.answer == state and example.query is None
            assert example.thought == ARROW.join(example.state_trace)
        elif example.benchmark == "box_move":
            state = tuple(example.start_state.split(","))
            assert sorted(state) == sorted(OBJECTS)
            trace = [state]
            for rule in example.operations:
                assert rule in BOX_OPERATIONS
                state = apply_box_rule(state, rule)
                trace.append(state)
            assert tuple(",".join(item) for item in trace) == example.state_trace
            assert example.query in POSITIONS
            assert example.answer == state[POSITIONS.index(example.query)]
            assert example.state_trace[-1] == ",".join(state)
        else:  # pragma: no cover - build_pilot_dataset validates the registry
            raise AssertionError(example.benchmark)


def test_parse_and_verify_gold_and_mutations(dataset):
    for benchmark in BENCHMARKS:
        example = next(
            e for e in dataset.ood if e.benchmark == benchmark and e.length == 9
        )
        states, answer = parse_completion(example.completion)
        assert states == example.state_trace
        assert answer == example.answer
        result = verify_completion(example, example.completion)
        assert result.ok and result.format_ok and result.thought_ok and result.answer_ok
        assert result.parsed_answer == example.answer
        assert result.parsed_states == example.state_trace
        assert result.error is None

        loose = (
            " \n"
            + THOUGHT_OPEN
            + (" → ".join(example.state_trace))
            + THOUGHT_CLOSE
            + ANSWER_OPEN
            + example.answer
            + ANSWER_CLOSE
            + "\n"
        )
        assert parse_completion(loose) == (example.state_trace, example.answer)

        alternatives = COLORS if benchmark == "color_rewrite" else OBJECTS
        wrong_answer = next(a for a in alternatives if a != example.answer)
        wrong_answer_text = _completion_from(example.state_trace, wrong_answer)
        result = verify_completion(example, wrong_answer_text)
        assert result.format_ok and result.thought_ok and not result.answer_ok
        assert result.parsed_answer == wrong_answer and not result.ok

        bad_trace = list(example.state_trace)
        if benchmark == "color_rewrite":
            bad_trace[1] = next(c for c in COLORS if c != bad_trace[1])
        else:
            first, second, third = bad_trace[1].split(",")
            bad_trace[1] = ",".join((second, first, third))
        wrong_thought_text = _completion_from(bad_trace, example.answer)
        result = verify_completion(example, wrong_thought_text)
        assert result.format_ok and not result.thought_ok and result.answer_ok
        assert not result.ok

        # Missing an intermediate state: still parses, but the thought is wrong.
        result = verify_completion(
            example, _completion_from(example.state_trace[:-1], example.answer)
        )
        assert result.format_ok and not result.thought_ok and not result.ok

        malformed = [
            "",
            example.answer,
            example.completion + "추가",
            "머리 " + example.completion,
            example.completion.replace(THOUGHT_CLOSE, ""),
            f"{THOUGHT_OPEN}{example.thought}{THOUGHT_CLOSE}{ANSWER_OPEN}{ANSWER_CLOSE}",
            f"{THOUGHT_OPEN}{THOUGHT_CLOSE}{ANSWER_OPEN}{example.answer}{ANSWER_CLOSE}",
        ]
        for text in malformed:
            with pytest.raises(CompletionFormatError):
                parse_completion(text)
            result = verify_completion(example, text)
            assert not result.format_ok and not result.ok
            assert result.parsed_states == () and result.parsed_answer is None


# ---------------------------------------------------------------------------
# Leakage, chance accuracy and shortcuts
# ---------------------------------------------------------------------------
def test_no_train_ood_leakage_or_duplicates(dataset, tokenizers):
    train_ids = {e.id for e in dataset.train}
    ood_ids = {e.id for e in dataset.ood}
    train_texts = {e.text for e in dataset.train}
    ood_texts = {e.text for e in dataset.ood}
    assert len(train_ids) == len(dataset.train)
    assert len(ood_ids) == len(dataset.ood)
    assert train_ids.isdisjoint(ood_ids)
    assert train_texts.isdisjoint(ood_texts)
    assert len(train_texts) == len(dataset.train)
    assert len(ood_texts) == len(dataset.ood)
    assert all(e.split == "train" for e in dataset.train)
    assert all(e.split == "ood" for e in dataset.ood)
    assert all(text not in train_texts for text in OOV_STRESS_TEXTS)
    # The BPE backend was fitted on the train split only.
    assert tokenizers["bpe"].vocab_info()["n_training_texts"] == len(dataset.train)


def test_ood_answer_balance_and_naive_baselines(dataset):
    assert chance_accuracy() == pytest.approx(1.0 / 3.0)
    for benchmark in BENCHMARKS:
        assert chance_accuracy(benchmark) == pytest.approx(1.0 / 3.0)
        ood = dataset.filter(split="ood", benchmark=benchmark)
        assert answer_distribution(ood) == {
            answer: 64
            for answer in (COLORS if benchmark == "color_rewrite" else OBJECTS)
        }
        for length in OOD_LENGTHS:
            subset = dataset.filter(
                split="ood", benchmark=benchmark, length=length
            )
            answers = Counter(e.answer for e in subset)
            assert len(answers) == 3 and set(answers.values()) == {16}

        # A count-only rule (predict the train-majority answer for L mod k)
        # is constant within each OOD length, where every answer has 16
        # examples -> exactly 16/48 = 1/3.
        for k in (2, 3, 4):
            lookup = {}
            for residue in range(k):
                counts = Counter(
                    e.answer
                    for e in dataset.train
                    if e.benchmark == benchmark and e.length % k == residue
                )
                lookup[residue] = counts.most_common(1)[0][0]
            accuracy = sum(
                lookup[e.length % k] == e.answer for e in ood
            ) / len(ood)
            assert accuracy == pytest.approx(1.0 / 3.0)

        copy_start = last_op_only = 0
        for example in ood:
            if benchmark == "color_rewrite":
                copy_prediction = example.start_state
                last_prediction = apply_color_rule(
                    example.start_state, example.operations[-1]
                )
            else:
                state = tuple(example.start_state.split(","))
                query_index = POSITIONS.index(example.query)
                copy_prediction = state[query_index]
                last_prediction = apply_box_rule(
                    state, example.operations[-1]
                )[query_index]
            copy_start += int(copy_prediction == example.answer)
            last_op_only += int(last_prediction == example.answer)
        # Neither shallow heuristic is close to solving the OOD set.
        assert copy_start / len(ood) < 0.45
        assert last_op_only / len(ood) < 0.45

        # No length-16 OOD sequence is a repetition of a length-1 or -2 motif.
        long_examples = dataset.filter(
            split="ood", benchmark=benchmark, length=16
        )
        periodic = [
            e
            for e in long_examples
            if all(e.operations[i] == e.operations[i % 2] for i in range(16))
        ]
        assert len(periodic) == 0


# ---------------------------------------------------------------------------
# OOV stress and measurement helpers
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("key", ["syllable", "jamo", "bpe"])
def test_closed_lexicon_ood_and_stress_oov(key, dataset, tokenizers):
    tokenizer = tokenizers[key]
    report = kt.evaluate_tokenizer(
        tokenizer,
        dataset.ood,
        stress_texts=OOV_STRESS_TEXTS,
        boundary_max_examples=3,
    )
    json.dumps(report, ensure_ascii=False)
    overall = report["overall"]
    assert overall["n_examples"] == len(dataset.ood) == 384
    assert overall["unk_tokens"] == 0
    assert overall["unseen_tokens"] == 0
    assert overall["unk_rate"] == 0.0
    assert overall["unseen_token_rate"] == 0.0
    assert overall["roundtrip_rate"] == 1.0
    assert report["by_split"]["ood"]["n_examples"] == 384
    assert set(report["by_benchmark"]) == set(BENCHMARKS)
    assert {int(length) for length in report["by_length"]} == set(OOD_LENGTHS)
    assert report["boundaries"]["n_examples"] == 3
    assert report["boundaries"]["word"]["recall"] == pytest.approx(1.0)
    morpheme_recall = report["boundaries"]["morpheme"]["recall"]
    if key in {"syllable", "jamo"}:
        assert morpheme_recall == pytest.approx(1.0)
    else:
        # BPE can merge across template morpheme boundaries inside a word.
        assert 0.0 < morpheme_recall < 1.0

    stress = report["stress"]
    assert stress["n_examples"] == len(OOV_STRESS_TEXTS)
    assert stress["tokens_total"] > 0
    if key in {"syllable", "jamo"}:
        assert stress["unk_rate"] > 0.4
        assert stress["roundtrip_rate"] < 0.5
        assert stress["unseen_token_rate"] == pytest.approx(stress["unk_rate"])
    else:
        assert stress["unk_tokens"] == 0
        assert stress["unk_rate"] == 0.0
        assert stress["roundtrip_rate"] == 1.0
        assert stress["unseen_token_rate"] > 0.5


def test_token_length_stats_and_boundary_metrics(dataset, tokenizers):
    sample = dataset.filter(
        split="ood", benchmark="color_rewrite", length=9
    )[:4] + dataset.filter(split="ood", benchmark="box_move", length=16)[:4]

    reports = kt.evaluate_tokenizers(
        tokenizers, sample, stress_texts=OOV_STRESS_TEXTS[:1], boundary_max_examples=3
    )
    assert list(reports) == list(tokenizers)
    for key, tokenizer in tokenizers.items():
        report = reports[key]
        assert report["name"] == tokenizer.name
        assert report["overall"]["n_examples"] == len(sample)
        stats = kt.token_length_stats(tokenizer, [e.text for e in sample])
        assert stats["n_examples"] == len(sample)
        assert stats["tokens_total"] == sum(
            len(tokenizer.encode(e.text)) for e in sample
        )
        assert stats["tokens_min"] <= stats["tokens_mean"] <= stats["tokens_max"]
        for level in ("word", "morpheme"):
            boundary = report["boundaries"][level]
            for field in (
                "precision",
                "recall",
                "f1",
                "all_token_precision",
                "all_token_recall",
                "all_token_f1",
            ):
                assert 0.0 <= boundary[field] <= 1.0
            assert boundary["all_token_f1"] <= boundary["f1"] + 1e-9
            assert boundary["n_examples"] == 3
        assert report["stress"]["n_examples"] == 1

    syllable_word = reports["syllable"]["boundaries"]["word"]
    jamo_word = reports["jamo"]["boundaries"]["word"]
    bpe_word = reports["bpe"]["boundaries"]["word"]
    # Syllable and jamo see the same *character* boundaries; the jamo
    # tokenizer's extra junctions are inside syllables and visible only in
    # the all-token view / token count.
    assert jamo_word["n_predicted"] == syllable_word["n_predicted"]
    assert jamo_word["n_token_boundaries"] > syllable_word["n_token_boundaries"]
    assert jamo_word["all_token_f1"] < jamo_word["f1"]
    assert bpe_word["f1"] > syllable_word["f1"]
    assert (
        reports["bpe"]["overall"]["tokens_mean"]
        < reports["syllable"]["overall"]["tokens_mean"]
        < reports["jamo"]["overall"]["tokens_mean"]
    )
    with pytest.raises(ValueError):
        kt.boundary_alignment(tokenizers["syllable"], sample, level="bogus")


# ---------------------------------------------------------------------------
# Supervised encoding, completion-only loss mask, collator
# ---------------------------------------------------------------------------
def test_supervised_encoding_loss_mask_and_collator(dataset, tokenizers):
    sample = _mixed_samples(dataset)
    assert len({len(e.text) for e in sample}) > 1

    for key, tokenizer in tokenizers.items():
        encoded = [encode_supervised(example, tokenizer) for example in sample]
        for example, item in zip(sample, encoded):
            prompt_ids = tuple(tokenizer.encode(example.prompt))
            completion_ids = tuple(tokenizer.encode(example.completion)) + (
                tokenizer.eos_token_id,
            )
            assert item.example_id == example.id
            assert item.prompt_ids == prompt_ids
            assert item.completion_ids == completion_ids
            assert item.input_ids == prompt_ids + completion_ids
            # No BPE merge crosses prompt -> completion for the pilot tokenizers.
            assert item.input_ids == tuple(tokenizer.encode(example.text)) + (
                tokenizer.eos_token_id,
            )
            assert item.prompt_len == len(prompt_ids)
            assert item.completion_len == len(completion_ids)
            assert item.total_len == len(item.input_ids)
            assert item.labels[: item.prompt_len] == (IGNORE_INDEX,) * item.prompt_len
            assert item.labels[item.prompt_len :] == completion_ids
            assert item.loss_mask[: item.prompt_len] == (False,) * item.prompt_len
            assert item.loss_mask[item.prompt_len :] == (True,) * item.completion_len
            assert sum(item.loss_mask) == item.completion_len
            assert all(isinstance(flag, bool) for flag in item.loss_mask)
            assert tokenizer.decode(item.completion_ids[:-1]) == example.completion
            assert tokenizer.decode(item.prompt_ids) == example.prompt

        no_eos = encode_supervised(sample[0], tokenizer, add_eos=False)
        assert no_eos.completion_ids == tuple(tokenizer.encode(sample[0].completion))
        assert no_eos.input_ids == tuple(tokenizer.encode(sample[0].text))
        assert sum(no_eos.loss_mask) == len(no_eos.completion_ids)

        collator = KoreanSupervisedCollator(tokenizer, add_eos=True)
        batch = collator(sample)
        assert isinstance(batch.input_ids, torch.Tensor)
        assert batch.input_ids.device.type == "cpu"
        batch_size = len(sample)
        max_len = max(item.total_len for item in encoded)
        assert batch.input_ids.shape == (batch_size, max_len)
        assert batch.labels.shape == (batch_size, max_len)
        assert batch.loss_mask.shape == (batch_size, max_len)
        assert batch.attention_mask.shape == (batch_size, max_len)
        assert batch.loss_mask.dtype == torch.bool
        assert batch.input_ids.dtype == torch.long
        assert batch.labels.dtype == torch.long
        assert batch.attention_mask.dtype == torch.long
        assert batch.batch_size == batch_size and batch.max_len == max_len
        assert len(batch) == batch_size
        assert batch.example_ids == tuple(example.id for example in sample)
        assert torch.equal(
            batch.lengths, torch.tensor([item.total_len for item in encoded])
        )
        assert torch.equal(
            batch.prompt_lengths,
            torch.tensor([item.prompt_len for item in encoded]),
        )
        assert torch.equal(
            batch.attention_mask.sum(dim=1), batch.lengths
        )
        assert torch.equal(
            batch.labels[batch.loss_mask], batch.input_ids[batch.loss_mask]
        )
        assert bool((batch.labels[~batch.loss_mask] == IGNORE_INDEX).all())
        assert torch.equal(
            batch.loss_mask.sum(dim=1),
            batch.lengths - batch.prompt_lengths,
        )

        for row, example in enumerate(sample):
            length = int(batch.lengths[row])
            expected_completion_len = len(tokenizer.encode(example.completion)) + 1
            assert int(batch.loss_mask[row].sum()) == expected_completion_len
            first_supervised = int(torch.nonzero(batch.loss_mask[row])[0])
            assert first_supervised == int(batch.prompt_lengths[row])
            # Right padding: PAD ids, -100 labels, False mask, 0 attention.
            pad_ids = batch.input_ids[row, length:]
            assert bool((pad_ids == tokenizer.pad_token_id).all())
            assert bool((batch.labels[row, length:] == IGNORE_INDEX).all())
            assert not bool(batch.loss_mask[row, length:].any())
            assert bool((batch.attention_mask[row, length:] == 0).all())

        direct = collate_supervised(encoded, pad_token_id=tokenizer.pad_token_id)
        for field in (
            "input_ids",
            "labels",
            "loss_mask",
            "attention_mask",
            "lengths",
            "prompt_lengths",
        ):
            assert torch.equal(getattr(batch, field), getattr(direct, field))
        convenience = batch_encode_supervised(sample, tokenizer, add_eos=True)
        assert torch.equal(batch.input_ids, convenience.input_ids)
        assert torch.equal(batch.labels, convenience.labels)
        assert torch.equal(batch.loss_mask, convenience.loss_mask)

        with pytest.raises(ValueError):
            collator([])
        with pytest.raises(ValueError):
            collate_supervised([])
