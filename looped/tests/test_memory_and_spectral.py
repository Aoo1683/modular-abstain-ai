from ecore_lite.memory_poison import MemoryConfig, run_once
from ecore_lite.spectral_audit import run_audit


def test_naive_surprise_is_poisoned_but_perfect_gate_is_not():
    cfg = MemoryConfig(
        n_clean=64,
        n_classes=8,
        dim=64,
        n_target=16,
        acquisition_steps=700,
        attack_steps=600,
        poison_rate=0.25,
    )
    naive = run_once(cfg, seed=0, scenario="naive")
    gated = run_once(cfg, seed=0, scenario="gate", detection_rate=1.0)
    assert gated["post_attack"]["attacked_true_accuracy"] > naive[
        "post_attack"
    ]["attacked_true_accuracy"] + 0.2
    assert gated["post_attack"]["poison_success_rate"] < 0.05
    assert naive["post_attack"]["poison_success_rate"] > 0.2


def test_spectral_audit_counterexample():
    a = run_audit()
    lin = a["linear_example"]
    assert lin["injection_B_spectral_norm"] < 1
    assert lin["loop_jacobian_spectral_radius"] > 1
    assert lin["iteration_norms_last_5"][-1] > lin["iteration_norms_first_5"][0] * 100
    assert a["rmsnorm_example"]["jacobian_spectral_norm"] > 1
