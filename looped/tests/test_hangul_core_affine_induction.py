from pathlib import Path

import torch

from hangul_core.affine_induction import (
    affine_split,
    build_affine_episodes,
    solve_affine_from_demos,
)
from hangul_core.permutation_induction import InContextPermutationCore


ROOT = Path(__file__).resolve().parents[1]


def test_affine_episodes_are_disjoint_and_exact_solver_is_perfect():
    train_funcs, test_funcs = affine_split(p=7, train_count=37)
    train = build_affine_episodes(train_funcs, p=7)
    test = build_affine_episodes(test_funcs, p=7)
    assert len(train) == 10878 and len(test) == 3528
    assert {e.tokens for e in train}.isdisjoint({e.tokens for e in test})
    assert sum(f[0] == 0 for f in test_funcs) == 2
    for e in test[:300]:
        t = e.tokens
        ans = solve_affine_from_demos((t[0], t[2]), (t[1] - 7, t[3] - 7), t[-1] - 14, 7)
        assert ans == e.target


def test_affine_probe_checkpoint_stays_near_chance_on_heldout_functions():
    model, cfg = InContextPermutationCore.load(
        ROOT / "results/hangul_core/e26_affine_induction/seed0.pt"
    )
    assert model.n_parameters == 69063
    _train_funcs, test_funcs = affine_split(p=7, train_count=37)
    test = build_affine_episodes(test_funcs, p=7)
    x = torch.tensor([e.tokens for e in test])
    y = torch.tensor([e.target for e in test])
    with torch.inference_mode():
        acc = float((model(x).argmax(-1) == y).float().mean())
    # The point of E26 is a negative result: far below the exact solver.
    assert 0.20 < acc < 0.45
