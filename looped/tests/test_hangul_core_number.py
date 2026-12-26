from pathlib import Path

import pytest

from hangul_core.cores import build_core
from hangul_core.data import core_sequences_from_examples
from hangul_core.knowledge import load_knowledge
from hangul_core.number_data import load_number_benchmark
from hangul_core.orchestrator import HangulCoreSystem
from hangul_core.realizer import KoreanTraceRealizer
from hangul_core.verifier import KoreanTraceVerifier


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def number_knowledge():
    return load_knowledge(ROOT / "knowledge" / "ko_number_v1.json")


def test_number_pack_is_mod10_arithmetic(number_knowledge):
    assert number_knowledge.task == "number_mod10"
    assert number_knowledge.n_states == 10 and number_knowledge.n_operations == 5
    assert [number_knowledge.state_name(i) for i in range(10)] == list("영일이삼사오육칠팔구")
    expected_delta = [1, 2, 3, -1, -2]
    for op, delta in zip(number_knowledge.operations, expected_delta):
        assert sorted(op.transition) == list(range(10))
        assert op.transition == tuple((start + delta) % 10 for start in range(10))
    assert number_knowledge.operation_names == ("1을 더해", "2를 더해", "3을 더해", "1을 빼", "2를 빼")


@pytest.mark.parametrize("style", ["compact", "natural"])
def test_number_loader_roundtrip_and_lengths(number_knowledge, style):
    bm = load_number_benchmark(style=style)
    assert len(bm.train) == len(bm.id_eval) == 512
    assert len(bm.ood_eval) == 640
    assert sorted({e.length for e in bm.ood_eval}) == [9, 10, 12, 16, 24]
    realizer = KoreanTraceRealizer(number_knowledge)
    verifier = KoreanTraceVerifier(number_knowledge)
    for e in [bm.train[0], bm.train[-1], bm.ood_eval[0], bm.ood_eval[-1]]:
        parsed = number_knowledge.parse_color_prompt(e.prompt)
        gold = tuple(number_knowledge.state_id(s) for s in e.state_trace)
        assert parsed.expected_state_ids == gold
        assert realizer.realize(gold).completion == e.completion
        assert verifier.verify(e.prompt, e.completion).ok
    seqs = core_sequences_from_examples([bm.ood_eval[-1]], number_knowledge)
    assert seqs[0].length == 24


def test_number_verifier_rejects_wrong_arithmetic(number_knowledge):
    verifier = KoreanTraceVerifier(number_knowledge)
    prompt = "시작: 구\n규칙: 1을 더해, 2를 빼\n마지막 수는?\n"
    good = "<생각>구→영→팔</생각><답>팔</답>"
    bad = "<생각>구→영→구</생각><답>구</답>"
    assert verifier.verify(prompt, good).ok
    report = verifier.verify(prompt, bad)
    assert not report.ok and not report.transitions_ok
    assert report.first_transition_error_index == 2


def test_number_core_contract_and_no_gold_leak(number_knowledge):
    bm = load_number_benchmark(style="compact")
    e = next(x for x in bm.ood_eval if x.length == 24)
    parsed = number_knowledge.parse_color_prompt(e.prompt)
    gold_after = parsed.expected_state_ids[1:]
    wrong = tuple((x + 1) % 10 for x in gold_after)
    core = build_core("gru", 10, 5, d_model=16, hidden_size=32)
    system = HangulCoreSystem(number_knowledge, core, device="cpu")
    from hangul_core.data import CoreSequence
    good = CoreSequence(parsed.start_state_id, parsed.operation_ids, gold_after)
    bad = CoreSequence(parsed.start_state_id, parsed.operation_ids, wrong)
    assert system._predict_after([good]) == system._predict_after([bad])
    out = system.answer(e.prompt)
    assert len(out.predicted_state_ids) == 25
    assert out.completion.startswith("<생각>") and out.completion.endswith("</답>")
