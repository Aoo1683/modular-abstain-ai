from pathlib import Path

import pytest
import torch

from hangul_core.bracket_data import (
    MAX_START_DEPTH,
    load_bracket_benchmark,
    sample_bracket_core_batch,
)
from hangul_core.knowledge import load_knowledge
from hangul_core.realizer import KoreanTraceRealizer
from hangul_core.verifier import KoreanTraceVerifier


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def bracket_knowledge():
    return load_knowledge(ROOT / "knowledge" / "ko_bracket_v1.json")


def test_bracket_pack_has_nonbijective_boundary_transitions(bracket_knowledge):
    assert bracket_knowledge.task == "bracket_depth"
    assert bracket_knowledge.n_states == 26
    assert bracket_knowledge.n_operations == 2
    assert bracket_knowledge.state_name(25) == "깊이오류"
    open_op, close_op = bracket_knowledge.operations
    assert open_op.transition[0] == 1 and open_op.transition[23] == 24
    assert open_op.transition[24] == 25 and open_op.transition[25] == 25
    assert close_op.transition[0] == 25 and close_op.transition[1] == 0
    assert close_op.transition[24] == 23 and close_op.transition[25] == 25
    # These are intentionally not permutations: the error state is absorbing.
    assert sorted(open_op.transition) != list(range(26))
    assert sorted(close_op.transition) != list(range(26))


@pytest.mark.parametrize("style", ["compact", "natural"])
def test_bracket_loader_prompts_realizer_verifier_roundtrip(bracket_knowledge, style):
    bm = load_bracket_benchmark(style=style)
    assert len(bm.train) == len(bm.id_eval) == 512
    assert len(bm.ood_eval) == 640
    assert sorted({e.length for e in bm.ood_eval}) == [9, 10, 12, 16, 24]
    realizer = KoreanTraceRealizer(bracket_knowledge)
    verifier = KoreanTraceVerifier(bracket_knowledge)
    for e in [bm.train[0], bm.train[-1], bm.id_eval[0], bm.ood_eval[0], bm.ood_eval[-1]]:
        parsed = bracket_knowledge.parse_color_prompt(e.prompt)
        gold = tuple(bracket_knowledge.state_id(s) for s in e.state_trace)
        assert parsed.expected_state_ids == gold
        assert realizer.realize(gold).completion == e.completion
        assert verifier.verify(e.prompt, e.completion).ok
    assert any(e.answer == "깊이오류" for e in bm.ood_eval)


def test_bracket_verifier_rejects_underflow_as_wrong_state(bracket_knowledge):
    verifier = KoreanTraceVerifier(bracket_knowledge)
    prompt = "시작: 깊이1\n규칙: 닫는 괄호, 닫는 괄호\n마지막 깊이는?\n"
    good = "<생각>깊이1→깊이0→깊이오류</생각><답>깊이오류</답>"
    bad = "<생각>깊이1→깊이0→깊이0</생각><답>깊이0</답>"
    assert verifier.verify(prompt, good).ok
    report = verifier.verify(prompt, bad)
    assert not report.ok and not report.transitions_ok
    assert report.first_transition_error_index == 2


def test_bracket_sampler_targets_and_start_range(bracket_knowledge):
    gen = torch.Generator().manual_seed(0)
    batch = sample_bracket_core_batch(bracket_knowledge, 32, 1, 8, generator=gen)
    assert int(batch["start_state"].min()) >= 0
    assert int(batch["start_state"].max()) <= MAX_START_DEPTH
    for i in range(32):
        start = int(batch["start_state"][i])
        length = int(batch["lengths"][i])
        ops = tuple(int(v) for v in batch["op_ids"][i, :length])
        expected = bracket_knowledge.apply_sequence(start, ops)
        assert tuple(int(v) for v in batch["targets"][i, :length]) == expected[1:]
