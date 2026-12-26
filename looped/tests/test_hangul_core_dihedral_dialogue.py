import torch

from hangul_core.dihedral_dialogue import DihedralConsensusDialogue


class _FakeModel:
    def __init__(self, prediction):
        self.prediction = prediction

    def eval(self):
        return self

    def __call__(self, tokens):
        logits = torch.zeros(1, 7)
        logits[0, self.prediction] = 1.0
        return logits


PROMPT = (
    "이동·반사 규칙을 예시로 알려줄게.\n상태 수: 7\n"
    "예시: 해→달, 달→별\n질문: 해 다음은?\n"
)


def test_d7_consensus_gate_accepts_two_and_three_and_abstains_below_threshold():
    models = [_FakeModel(0), _FakeModel(0), _FakeModel(1)]
    d2 = DihedralConsensusDialogue(models, threshold=2)
    t = d2.handle(PROMPT)
    assert t.intent == "d7_consensus_solved" and t.answer == "해"
    assert "2개가" in t.reply and t.ok is False  # not unanimous, so not fully verified
    d3 = DihedralConsensusDialogue(models, threshold=3)
    t = d3.handle(PROMPT)
    assert t.intent == "d7_abstain" and t.answer is None and "모르겠습니다" in t.reply
    # All three agreeing is accepted at threshold 3 and marked ok.
    d_all = DihedralConsensusDialogue(
        [_FakeModel(0), _FakeModel(0), _FakeModel(0)], threshold=3
    )
    t = d_all.handle(PROMPT)
    assert t.intent == "d7_consensus_solved" and t.answer == "해" and t.ok is True


def test_d7_dialogue_one_demo_query_seen_and_ambiguous_probe():
    d2 = DihedralConsensusDialogue([_FakeModel(0)] * 3, threshold=2)
    one = "이동·반사 규칙을 예시로 알려줄게.\n상태 수: 7\n예시: 해→달\n질문: 해 다음은?\n"
    t = d2.handle(one)
    # Query is the observed input: its answer is fixed immediately.
    assert t.intent == "d7_verified_solved" and t.answer == "달" and t.ok is True
    # Query unseen: shift vs reflection remain ambiguous; one probe resolves.
    one_unseen = "이동·반사 규칙을 예시로 알려줄게.\n상태 수: 7\n예시: 해→달\n질문: 별 다음은?\n"
    d = DihedralConsensusDialogue([_FakeModel(0)] * 3, threshold=2)
    t = d.handle(one_unseen)
    assert t.intent == "d7_ambiguous" and t.answer is None and d.pending is not None
    t = d.handle("달→별")
    assert t.intent == "d7_verified_solved" and t.answer == "구름" and d.pending is None


def test_d7_fallback_verifies_and_corrects_wrong_neural_consensus():
    d = DihedralConsensusDialogue(
        [_FakeModel(0), _FakeModel(0), _FakeModel(0)], threshold=2, fallback=True
    )
    t = d.handle(PROMPT)
    assert t.intent == "d7_verified_solved" and t.answer == "달" and t.ok is True
    assert "후보열거" in t.reply
