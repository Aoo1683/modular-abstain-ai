from pathlib import Path

import torch

from hangul_core.dihedral_induction import build_dihedral_episodes, dihedral_split
from hangul_core.permutation_induction import InContextPermutationCore


ROOT = Path(__file__).resolve().parents[1]


def test_wide_d7_checkpoint_config_roundtrip_and_accuracy():
    model, cfg = InContextPermutationCore.load(
        ROOT / "results/hangul_core/e42_wide_d7/seed0.pt"
    )
    assert cfg["d_model"] == 128 and cfg["n_heads"] == 8
    assert cfg["d_ff"] == 256 and cfg["n_layers"] == 2
    assert model.n_parameters == 269191
    _tr, te = dihedral_split(p=7, train_count=10)
    test = build_dihedral_episodes(te, p=7)
    x = torch.tensor([e.tokens for e in test])
    y = torch.tensor([e.target for e in test])
    with torch.inference_mode():
        acc = float((model(x).argmax(-1) == y).float().mean())
    assert 0.60 < acc < 0.65


def test_e43_wide_multisplit_checkpoint_loads():
    model, cfg = InContextPermutationCore.load(
        ROOT / "results/hangul_core/e43_wide_d7_multisplit/split20261227_seed0.pt"
    )
    assert model.n_parameters == cfg["n_parameters"] == 269191
    _tr, te = dihedral_split(p=7, train_count=10, seed=20261227)
    test = build_dihedral_episodes(te, p=7)
    x = torch.tensor([e.tokens for e in test])
    y = torch.tensor([e.target for e in test])
    with torch.inference_mode():
        acc = float((model(x).argmax(-1) == y).float().mean())
    assert 0.88 < acc < 0.91
