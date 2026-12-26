from pathlib import Path

from hangul_core.induction_task import (
    apply_inferred,
    build_color_induction,
    build_number_induction,
    infer_rule,
    parse_induction_prompt,
    render_rule_decision,
    rule_evidence,
    transition_loglikelihoods,
)
from hangul_core.knowledge import load_knowledge
from hangul_core.task_registry import system_from_checkpoint


ROOT = Path(__file__).resolve().parents[1]


def test_induction_prompts_do_not_name_ops_and_identify_unique_rule():
    color_k = load_knowledge(ROOT / "knowledge" / "ko_color_v1.json")
    number_k = load_knowledge(ROOT / "knowledge" / "ko_number_v1.json")
    for task, k, examples in (
        ("color_rewrite", color_k, build_color_induction(color_k)),
        ("number_mod10", number_k, build_number_induction(number_k)),
    ):
        assert examples
        for e in examples:
            # The prompt only supplies states/demonstrations, never an op name.
            for name in k.operation_names:
                assert name not in e.prompt
            parsed = parse_induction_prompt(e.prompt, k)
            assert parsed.demo_before == e.demo_before
            assert parsed.demo_after == e.demo_after
            assert parsed.query_start == e.query_start and parsed.repeats == e.repeats
            possible = {
                tuple(k.apply_operation(b, op) for b in e.demo_before)
                for op in range(k.n_operations)
            }
            assert len(possible) == k.n_operations


def test_trained_core_selects_hidden_rule_by_demo_likelihood_and_applies_it():
    k = load_knowledge(ROOT / "knowledge" / "ko_color_v1.json")
    examples = build_color_induction(k)
    _task, system = system_from_checkpoint(
        ROOT / "results/hangul_core/e1b_matched/gru_seed0.pt"
    )
    logp = transition_loglikelihoods(system, k.n_states, k.n_operations)
    for e in examples[:5]:
        pred_op, probs = infer_rule(e, logp)
        assert pred_op == e.gold_op
        after = apply_inferred(system, e.query_start, pred_op, e.repeats)
        assert after == e.gold_after
        assert k.state_name(after[-1]) == e.gold_answer


def test_evidence_gate_abstains_when_rule_is_ambiguous_or_inconsistent():
    from hangul_core.induction_noise_eval import _noisy_three_demo_cases

    k = load_knowledge(ROOT / "knowledge" / "ko_color_v1.json")
    _task, system = system_from_checkpoint(
        ROOT / "results/hangul_core/e1b_matched/gru_seed0.pt"
    )
    logp = transition_loglikelihoods(system, k.n_states, k.n_operations)
    # One observation 빨강→파랑: next-colour and red↔blue are both consistent.
    amb = rule_evidence([0], [1], logp)
    assert amb["status"] == "ambiguous" and amb["candidates"] == [0, 2]
    reply = render_rule_decision(k, amb)
    assert "하나로 정할 수 없습니다" in reply and "예시를 하나 더" in reply
    # A clean two-demo case identifies the rule uniquely.
    clean = rule_evidence([0, 1], [1, 2], logp)
    assert clean["status"] == "decided" and clean["candidates"] == [0]
    assert "하나로 정합니다" in render_rule_decision(k, clean)
    # A corrupted three-demo case must not be turned into a confident answer.
    noisy = _noisy_three_demo_cases(k)[0]
    obs = noisy["obs"]
    inc = rule_evidence([x for x, _ in obs], [y for _, y in obs], logp)
    assert inc["status"] == "inconsistent" and inc["candidates"] == []
    assert "확정할 수 없습니다" in render_rule_decision(k, inc)
