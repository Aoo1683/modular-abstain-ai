import torch
import pytest

from hangul_core.ensemble_gate import agreement_gate_summary


def test_agreement_gate_threshold_tradeoff():
    preds = torch.tensor([
        [1, 2, 0],
        [1, 2, 1],
        [1, 3, 2],
    ])
    targets = torch.tensor([1, 2, 0])
    s = agreement_gate_summary(preds, targets)
    assert s["n"] == 3 and s["n_models"] == 3
    assert s["individual_accuracy"] == pytest.approx([1.0, 2 / 3, 1 / 3])
    assert s["thresholds"]["1"]["coverage"] == 1.0
    assert s["thresholds"]["2"]["accepted_n"] == 2
    assert s["thresholds"]["2"]["accuracy_on_accepted"] == 1.0
    assert s["thresholds"]["3"]["accepted_n"] == 1
    assert s["all_disagree_n"] == 1
    assert s["all_disagree_majority_accuracy"] == 1.0
