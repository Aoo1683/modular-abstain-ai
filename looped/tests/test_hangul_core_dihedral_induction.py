from pathlib import Path

import torch

from hangul_core.dihedral_induction import (
    build_dihedral_episodes,
    dihedral_split,
    solve_dihedral_from_demos,
)
from hangul_core.permutation_induction import InContextPermutationCore


ROOT = Path(__file__).resolve().parents[1]


def test_dihedral_split_episodes_and_exact_solver():
    train_funcs, test_funcs = dihedral_split(p=7, train_count=10)
    assert len(train_funcs) == 10 and len(test_funcs) == 4
    train = build_dihedral_episodes(train_funcs, p=7)
    test = build_dihedral_episodes(test_funcs, p=7)
    assert len(train) == 2940 and len(test) == 1176
    assert {e.tokens for e in train}.isdisjoint({e.tokens for e in test})
    for e in test[:200]:
        t = e.tokens
        ans = solve_dihedral_from_demos((t[0], t[2]), (t[1] - 7, t[3] - 7), t[-1] - 14, 7)
        assert ans == e.target


def test_dihedral_seed0_checkpoint_partially_generalizes():
    model, _ = InContextPermutationCore.load(
        ROOT / "results/hangul_core/e27_dihedral_induction/seed0.pt"
    )
    _train_funcs, test_funcs = dihedral_split(p=7, train_count=10)
    test = build_dihedral_episodes(test_funcs, p=7)
    x = torch.tensor([e.tokens for e in test])
    y = torch.tensor([e.target for e in test])
    with torch.inference_mode():
        acc = float((model(x).argmax(-1) == y).float().mean())
    assert 0.85 < acc < 0.95


def test_core_dropout_config_roundtrips_through_save_load(tmp_path):
    model = InContextPermutationCore(n_states=7, max_pos=5, dropout=0.2)
    path = tmp_path / "dropout_core.pt"
    model.save(path)
    loaded, cfg = InContextPermutationCore.load(path)
    assert cfg["dropout"] == 0.2 and loaded.dropout == 0.2
    assert loaded.n_parameters == model.n_parameters
