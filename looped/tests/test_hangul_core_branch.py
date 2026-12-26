from pathlib import Path

import pytest
import torch

from hangul_core.branch_data import load_branch_benchmark
from hangul_core.cores import build_core
from hangul_core.data import core_sequences_from_examples
from hangul_core.knowledge import KoreanKnowledgePack, load_knowledge
from hangul_core.orchestrator import HangulCoreSystem
from hangul_core.realizer import KoreanTraceRealizer
from hangul_core.verifier import KoreanTraceVerifier


ROOT = Path(__file__).resolve().parents[1]
BRANCH_PATH = ROOT / "knowledge" / "ko_branch_v1.json"


@pytest.fixture(scope="module")
def branch_knowledge() -> KoreanKnowledgePack:
    return load_knowledge(BRANCH_PATH)


def test_branch_pack_encodes_condition_dependent_state(branch_knowledge):
    assert branch_knowledge.task == "color_branch"
    assert branch_knowledge.n_states == 6
    assert branch_knowledge.n_operations == 4
    for op in branch_knowledge.operations:
        assert sorted(op.transition) == list(range(6))
    # next-colour only changes open states; closed states remain fixed
    assert branch_knowledge.state_name(branch_knowledge.apply_operation(0, 1)) == "파랑,열림"
    assert branch_knowledge.state_name(branch_knowledge.apply_operation(1, 1)) == "빨강,닫힘"
    assert branch_knowledge.state_name(branch_knowledge.apply_operation(0, 0)) == "빨강,닫힘"
    # closed-only next colour leaves open states unchanged
    assert branch_knowledge.state_name(branch_knowledge.apply_operation(0, 2)) == "빨강,열림"
    assert branch_knowledge.state_name(branch_knowledge.apply_operation(1, 2)) == "파랑,닫힘"
    # conditional swap only on open states
    assert branch_knowledge.state_name(branch_knowledge.apply_operation(0, 3)) == "파랑,열림"
    assert branch_knowledge.state_name(branch_knowledge.apply_operation(1, 3)) == "빨강,닫힘"


@pytest.mark.parametrize("style", ["compact", "natural"])
def test_branch_loader_parser_realizer_verifier_roundtrip(branch_knowledge, style):
    bm = load_branch_benchmark(style=style)
    assert len(bm.id_eval) == 512
    assert len(bm.ood_eval) == 512
    assert sorted({e.length for e in bm.id_eval}) == list(range(1, 9))
    assert sorted({e.length for e in bm.ood_eval}) == [9, 10, 12, 16]
    realizer = KoreanTraceRealizer(branch_knowledge)
    verifier = KoreanTraceVerifier(branch_knowledge)
    for e in [bm.train[0], bm.train[-1], bm.id_eval[0], bm.ood_eval[0], bm.ood_eval[-1]]:
        parsed = branch_knowledge.parse_color_prompt(e.prompt)
        gold_ids = tuple(branch_knowledge.state_id(s) for s in e.state_trace)
        assert parsed.expected_state_ids == gold_ids
        assert realizer.realize(gold_ids).completion == e.completion
        assert verifier.verify(e.prompt, e.completion).ok
    seqs = core_sequences_from_examples(
        [e for e in bm.ood_eval if e.length == 16][:3], branch_knowledge
    )
    assert all(s.length == 16 for s in seqs)


def test_branch_verifier_rejects_wrong_condition_result(branch_knowledge):
    verifier = KoreanTraceVerifier(branch_knowledge)
    prompt = "시작: 빨강,열림\n규칙: 문 상태를 뒤집어, 열려 있으면 다음 색으로\n마지막 상태는?\n"
    good = "<생각>빨강,열림→빨강,닫힘→빨강,닫힘</생각><답>빨강,닫힘</답>"
    assert verifier.verify(prompt, good).ok
    # forgetting the closed-door condition would incorrectly apply next-colour
    bad = "<생각>빨강,열림→빨강,닫힘→파랑,닫힘</생각><답>파랑,닫힘</답>"
    bad_report = verifier.verify(prompt, bad)
    assert not bad_report.ok and not bad_report.transitions_ok
    assert bad_report.first_transition_error_index == 2


def test_branch_core_contract_and_no_gold_leak(branch_knowledge):
    bm = load_branch_benchmark(style="compact")
    e = bm.ood_eval[0]
    parsed = branch_knowledge.parse_color_prompt(e.prompt)
    gold_after = parsed.expected_state_ids[1:]
    torch.manual_seed(0)
    core = build_core("gru", 6, 4, d_model=16, hidden_size=32)
    system = HangulCoreSystem(branch_knowledge, core, device="cpu")
    from hangul_core.data import CoreSequence
    wrong = tuple((x + 1) % 6 for x in gold_after)
    good_seq = CoreSequence(parsed.start_state_id, parsed.operation_ids, gold_after)
    bad_seq = CoreSequence(parsed.start_state_id, parsed.operation_ids, wrong)
    assert system._predict_after([good_seq]) == system._predict_after([bad_seq])
    out = system.answer(e.prompt)
    assert len(out.predicted_state_ids) == e.length + 1
    assert out.completion.startswith("<생각>") and out.completion.endswith("</답>")
