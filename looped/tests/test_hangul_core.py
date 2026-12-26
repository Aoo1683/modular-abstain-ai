from pathlib import Path

import pytest
import torch

from hangul_core.cores import GRUStateCore, RLTStateCore, build_core, count_parameters
from hangul_core.data import (
    CoreSequence,
    core_sequences_from_examples,
    load_color_benchmark,
    pad_core_sequences,
    sample_color_core_batch,
)
from hangul_core.knowledge import (
    KnowledgePackError,
    KoreanKnowledgePack,
    PromptParseError,
    load_knowledge,
)
from hangul_core.orchestrator import HangulCoreSystem
from hangul_core.realizer import KoreanTraceRealizer
from hangul_core.rerank import beam_state_paths
from hangul_core.train_color_core import _batch_loss
from hangul_core.verifier import KoreanTraceVerifier


ROOT = Path(__file__).resolve().parents[1]
KNOWLEDGE_PATH = ROOT / "knowledge" / "ko_color_v1.json"


@pytest.fixture(scope="module")
def knowledge() -> KoreanKnowledgePack:
    return load_knowledge(KNOWLEDGE_PATH)


@pytest.fixture(scope="module")
def benchmark():
    return load_color_benchmark(
        style="compact",
        train_per_length=2,
        eval_per_answer=1,
    )


def test_knowledge_is_external_auditable_and_operations_are_permutations(knowledge):
    raw = knowledge.to_dict()
    assert raw["pack_id"] == "ko_color_v1"
    assert knowledge.state_names == ("빨강", "파랑", "노랑")
    for op in knowledge.operations:
        assert sorted(op.transition) == [0, 1, 2]
    assert knowledge.apply_operation(0, 0) == 1  # 빨강 --다음--> 파랑
    assert knowledge.apply_operation(1, 1) == 0  # 파랑 --이전--> 빨강
    # Changing an external knowledge pack must not depend on old core weights.
    changed = KoreanKnowledgePack.from_dict(raw)
    assert changed.to_dict() == raw
    bad = dict(raw)
    bad["operations"] = [dict(raw["operations"][0], transition=[0, 0, 0])] + list(
        raw["operations"][1:]
    )
    with pytest.raises(KnowledgePackError):
        KoreanKnowledgePack.from_dict(bad)


def test_parser_realizer_and_verifier_reproduce_both_korean_prompt_styles(
    knowledge: KoreanKnowledgePack,
):
    natural = load_color_benchmark(
        style="natural", train_per_length=2, eval_per_answer=1
    )
    realizer = KoreanTraceRealizer(knowledge)
    verifier = KoreanTraceVerifier(knowledge)
    for example in list(natural.train) + list(natural.id_eval) + list(natural.ood_eval):
        parsed = knowledge.parse_color_prompt(example.prompt)
        gold_ids = tuple(knowledge.state_id(s) for s in example.state_trace)
        assert parsed.expected_state_ids == gold_ids
        assert parsed.operation_ids == tuple(
            knowledge.operation_id(op) for op in example.operations
        )
        rendered = realizer.realize(gold_ids)
        assert rendered.completion == example.completion
        report = verifier.verify(example.prompt, example.completion)
        assert report.ok and report.format_ok and report.transitions_ok and report.answer_ok
    compact = load_color_benchmark(style="compact", train_per_length=2, eval_per_answer=1)
    for example in list(compact.train) + list(compact.id_eval):
        parsed = knowledge.parse_color_prompt(example.prompt)
        assert parsed.style == "compact"
        report = verifier.verify(example.prompt, example.completion)
        assert report.ok


def test_verifier_rejects_wrong_state_and_wrong_answer(knowledge):
    verifier = KoreanTraceVerifier(knowledge)
    prompt = "시작: 빨강\n규칙: 다음 색\n마지막 색은?\n"
    good = "<생각>빨강→파랑</생각><답>파랑</답>"
    assert verifier.verify(prompt, good).ok
    wrong_state = verifier.verify(prompt, "<생각>빨강→노랑</생각><답>노랑</답>")
    assert not wrong_state.ok
    assert not wrong_state.transitions_ok
    assert wrong_state.first_transition_error_index == 1
    wrong_answer = verifier.verify(prompt, "<생각>빨강→파랑</생각><답>노랑</답>")
    assert not wrong_answer.ok
    assert wrong_answer.transitions_ok and not wrong_answer.answer_ok
    malformed = verifier.verify(prompt, "빨강에서 파랑")
    assert not malformed.ok and not malformed.format_ok
    with pytest.raises(PromptParseError):
        knowledge.parse_color_prompt("규칙 없는 문장")


def test_symbolic_data_loss_and_batch_targets(knowledge: KoreanKnowledgePack):
    benchmark = load_color_benchmark(style="compact", train_per_length=2, eval_per_answer=1)
    seqs = core_sequences_from_examples(benchmark.train[:8], knowledge)
    padded = pad_core_sequences(seqs)
    assert padded["op_ids"].shape == padded["targets"].shape
    for row, seq in enumerate(seqs):
        assert padded["lengths"][row] == seq.length
        assert padded["op_ids"][row, : seq.length].tolist() == list(seq.operation_ids)
        assert padded["targets"][row, : seq.length].tolist() == list(seq.state_after)
        assert seq.state_trace == knowledge.apply_sequence(seq.start_state, seq.operation_ids)
    generator = torch.Generator().manual_seed(0)
    batch = sample_color_core_batch(knowledge, 16, 1, 8, generator=generator)
    assert batch["start_state"].shape == (16,)
    assert batch["op_ids"].shape == batch["targets"].shape
    for row in range(16):
        length = int(batch["lengths"][row])
        ops = batch["op_ids"][row, :length].tolist()
        trace = knowledge.apply_sequence(int(batch["start_state"][row]), ops)[1:]
        assert batch["targets"][row, :length].tolist() == list(trace)


def test_both_cores_accept_grounded_symbols_only_and_backprop(knowledge):
    starts = torch.tensor([0, 1, 2])
    ops = torch.tensor([[0, 1, 2, 0], [3, 4, 0, 0], [1, 1, 1, 1]])
    lengths = torch.tensor([2, 3, 4])
    for core in (
        GRUStateCore(knowledge.n_states, knowledge.n_operations, d_model=16, hidden_size=32),
        RLTStateCore(knowledge.n_states, knowledge.n_operations, d_model=16, n_heads=2, d_ff=32, max_pos=16),
    ):
        logits = core(starts, ops, lengths)
        assert logits.shape == (3, 4, 3)
        assert torch.isfinite(logits).all()
        assert count_parameters(core) > 0
        loss = logits[:, :, 0].sum()
        loss.backward()
        assert any(p.grad is not None for p in core.parameters())
    factory_gru = build_core("gru", 3, 5, d_model=16, hidden_size=32)
    factory_rlt = build_core("rlt", 3, 5, d_model=16, n_heads=2, d_ff=32, max_pos=16)
    assert isinstance(factory_gru, GRUStateCore)
    assert isinstance(factory_rlt, RLTStateCore)
    with pytest.raises(ValueError):
        build_core("nope", 3, 5)


def test_orchestrator_contract_and_external_knowledge_surface(knowledge):
    # A tiny untrained core still exercises the full modular contract.
    torch.manual_seed(0)
    core = build_core("gru", 3, 5, d_model=8, hidden_size=16)
    system = HangulCoreSystem(knowledge, core, device="cpu")
    prompt = "시작: 빨강\n규칙: 다음 색\n마지막 색은?\n"
    answer = system.answer(prompt)
    assert answer.completion.startswith("<생각>")
    assert answer.completion.endswith("</답>")
    assert len(answer.predicted_state_ids) == 2
    assert answer.parsed.start_state_id == 0
    assert answer.parsed.length == 1
    assert isinstance(answer.verification.ok, bool)

    # Rename only the external state surface. The same numeric core checkpoint
    # can be placed behind a different Korean realizer/lexicon without retraining.
    raw = knowledge.to_dict()
    raw["states"] = [
        {"id": 0, "name": "하양"}, {"id": 1, "name": "검정"}, {"id": 2, "name": "초록"}
    ]
    changed = KoreanKnowledgePack.from_dict(raw)
    output = KoreanTraceRealizer(changed).realize([0, 1])
    assert output.completion == "<생각>하양→검정</생각><답>검정</답>"
    assert output.state_ids == (0, 1)


def test_inference_path_never_reads_gold_targets_from_core_sequence(knowledge):
    """The evaluator stores targets, but inference must not consume them."""
    torch.manual_seed(0)
    core = build_core("gru", 3, 5, d_model=8, hidden_size=16)
    system = HangulCoreSystem(knowledge, core, device="cpu")
    prompt = "시작: 빨강\n규칙: 다음 색, 이전 색, 빨강↔파랑\n마지막 색은?\n"
    parsed = knowledge.parse_color_prompt(prompt)
    gold_targets = parsed.expected_state_ids[1:]
    wrong_targets = tuple((g + 1) % 3 for g in gold_targets)
    with_gold = CoreSequence(parsed.start_state_id, parsed.operation_ids, gold_targets)
    with_wrong = CoreSequence(parsed.start_state_id, parsed.operation_ids, wrong_targets)
    assert system._predict_after([with_gold]) == system._predict_after([with_wrong])
    answer = system.answer(prompt)
    assert answer.predicted_state_ids[1:] == system._predict_after([with_gold])[0]


def test_process_supervision_modes_change_only_the_training_mask():
    torch.manual_seed(0)
    core = build_core("gru", 3, 5, d_model=8, hidden_size=16)
    batch = {
        "start_state": torch.tensor([0, 1]),
        "op_ids": torch.tensor([[0, 1, 2], [3, 4, 0]]),
        "lengths": torch.tensor([1, 3]),
        "targets": torch.tensor([[1, 0, 0], [0, 2, 1]]),
    }
    full_loss, full_logits, full_mask = _batch_loss(core, batch, supervision="full")
    final_loss, final_logits, final_mask = _batch_loss(core, batch, supervision="final")
    assert torch.equal(full_logits, final_logits)
    assert int(full_mask.sum()) == 4
    assert int(final_mask.sum()) == 2
    assert final_mask.tolist() == [[True, False, False], [False, False, True]]
    assert torch.isfinite(full_loss) and torch.isfinite(final_loss)


def test_beam_state_paths_is_sorted_and_keeps_argmax_top_path():
    logits = torch.tensor(
        [[2.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 3.0]], dtype=torch.float32
    )
    for width in (1, 3, 9, 64):
        candidates = beam_state_paths(logits, width)
        assert len(candidates) == min(width, 3 ** 3)
        assert candidates[0].path == (0, 1, 2)
        assert all(
            candidates[i].logprob >= candidates[i + 1].logprob
            for i in range(len(candidates) - 1)
        )
        assert all(c.path in [(a, b, c) for a in range(3) for b in range(3) for c in range(3)] for c in candidates)
