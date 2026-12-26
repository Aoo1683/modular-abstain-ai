from pathlib import Path

import pytest
import torch

from hangul_core.box_data import (
    box_sequences_from_examples,
    load_box_benchmark,
    sample_box_core_batch,
)
from hangul_core.box_task import (
    BoxCoreSystem,
    BoxKnowledgePack,
    BoxTraceRealizer,
    BoxTraceVerifier,
    load_box_knowledge,
)
from hangul_core.cores import build_core, count_parameters
from hangul_core.data import CoreSequence, pad_core_sequences
from hangul_core.knowledge import KnowledgePackError, PromptParseError


ROOT = Path(__file__).resolve().parents[1]
BOX_KNOWLEDGE_PATH = ROOT / "knowledge" / "ko_box_v1.json"


@pytest.fixture(scope="module")
def box_knowledge() -> BoxKnowledgePack:
    return load_box_knowledge(BOX_KNOWLEDGE_PATH)


def test_box_knowledge_states_transitions_and_permutations(box_knowledge):
    assert box_knowledge.n_states == 6
    assert box_knowledge.n_operations == 5
    assert box_knowledge.state_names[0] == "사과,공,열쇠"
    for op in box_knowledge.operations:
        assert sorted(op.transition) == list(range(6))
    # Cross-check every state/op with the old benchmark's semantic function.
    from ecore_lite.korean_task import BOX_OPERATIONS, apply_box_rule
    for op in box_knowledge.operations:
        for state_id in range(6):
            state = box_knowledge.state_objects(state_id)
            got = box_knowledge.state_objects(box_knowledge.apply_operation(state_id, op.id))
            want = apply_box_rule(state, BOX_OPERATIONS[op.id])
            assert got == want
    raw = box_knowledge.to_dict()
    assert BoxKnowledgePack.from_dict(raw).to_dict() == raw
    bad = dict(raw)
    bad["operations"] = [
        dict(raw["operations"][0], transition=[0] * 6), *raw["operations"][1:]
    ]
    with pytest.raises(KnowledgePackError):
        BoxKnowledgePack.from_dict(bad)


def test_box_parser_realizer_verifier_reproduce_benchmark_both_styles(box_knowledge):
    for style in ("compact", "natural"):
        bm = load_box_benchmark(
            style=style, train_per_length=2, eval_per_answer=1
        )
        realizer = BoxTraceRealizer(box_knowledge)
        verifier = BoxTraceVerifier(box_knowledge)
        for example in [bm.train[0], bm.train[-1], bm.id_eval[0], bm.ood_eval[0]]:
            parsed = box_knowledge.parse_box_prompt(example.prompt)
            gold = tuple(box_knowledge.state_id(s) for s in example.state_trace)
            assert parsed.expected_state_ids == gold
            assert parsed.query_position == example.query
            assert parsed.expected_answer == example.answer
            assert parsed.style == style
            rendered = realizer.realize(gold, parsed.query_position_id)
            assert rendered.completion == example.completion
            report = verifier.verify(example.prompt, example.completion)
            assert report.ok and report.transitions_ok and report.answer_ok


def test_box_verifier_rejects_wrong_state_and_wrong_query_answer(box_knowledge):
    verifier = BoxTraceVerifier(box_knowledge)
    prompt = "시작: 사과,공,열쇠\n왼쪽→오른쪽 순서\n규칙: 사과↔공\n묻기: 왼쪽\n"
    good = "<생각>사과,공,열쇠→공,사과,열쇠</생각><답>공</답>"
    assert verifier.verify(prompt, good).ok
    # The thought after the rule is wrong.
    bad_state = verifier.verify(prompt, "<생각>사과,공,열쇠→사과,열쇠,공</생각><답>사과</답>")
    assert not bad_state.ok and not bad_state.transitions_ok
    assert bad_state.first_transition_error_index == 1
    # Correct thought path, wrong queried object.
    bad_answer = verifier.verify(prompt, "<생각>사과,공,열쇠→공,사과,열쇠</생각><답>열쇠</답>")
    assert not bad_answer.ok and bad_answer.transitions_ok and not bad_answer.answer_ok
    assert not verifier.verify(prompt, "사과 공 열쇠").format_ok
    with pytest.raises(PromptParseError):
        box_knowledge.parse_box_prompt("규칙 없는 문장")


def test_box_symbolic_data_and_sampled_targets(box_knowledge):
    bm = load_box_benchmark(style="compact", train_per_length=2, eval_per_answer=1)
    sequences = box_sequences_from_examples(bm.train[:10], box_knowledge)
    padded = pad_core_sequences(sequences)
    assert padded["start_state"].shape == (10,)
    for row, seq in enumerate(sequences):
        assert padded["targets"][row, : seq.length].tolist() == list(seq.state_after)
    gen = torch.Generator().manual_seed(1)
    batch = sample_box_core_batch(box_knowledge, 12, 1, 8, generator=gen)
    for row in range(12):
        length = int(batch["lengths"][row])
        ops = batch["op_ids"][row, :length].tolist()
        trace = box_knowledge.apply_sequence(int(batch["start_state"][row]), ops)[1:]
        assert batch["targets"][row, :length].tolist() == list(trace)


def test_box_core_contract_and_inference_does_not_read_gold_target(box_knowledge):
    torch.manual_seed(0)
    core = build_core("gru", box_knowledge.n_states, box_knowledge.n_operations,
                      d_model=16, hidden_size=32)
    assert count_parameters(core) > 0
    system = BoxCoreSystem(box_knowledge, core, device="cpu")
    prompt = "시작: 사과,공,열쇠\n왼쪽→오른쪽 순서\n규칙: 사과↔공, 모두 왼쪽으로 한 칸 밀어\n묻기: 왼쪽\n"
    parsed = box_knowledge.parse_box_prompt(prompt)
    correct_targets = parsed.expected_state_ids[1:]
    wrong_targets = tuple((x + 1) % 6 for x in correct_targets)
    seq_good = CoreSequence(parsed.start_state_id, parsed.operation_ids, correct_targets)
    seq_bad = CoreSequence(parsed.start_state_id, parsed.operation_ids, wrong_targets)
    assert system._predict_after([seq_good]) == system._predict_after([seq_bad])
    out = system.answer(prompt)
    assert len(out.predicted_state_ids) == parsed.length + 1
    assert out.completion.startswith("<생각>") and "<답>" in out.completion
    assert isinstance(out.verification.ok, bool)
