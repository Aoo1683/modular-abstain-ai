from pathlib import Path

import torch

from hangul_core.permutation_induction import (
    InContextPermutationCore,
    build_permutation_episodes,
    build_sampled_permutation_episodes,
    permutation_split,
)


ROOT = Path(__file__).resolve().parents[1]


def test_permutation_split_and_episode_tokens_are_disjoint():
    train_perms, test_perms = permutation_split(n_states=4, train_count=16)
    train = build_permutation_episodes(train_perms)
    test = build_permutation_episodes(test_perms)
    assert len(train_perms) == 16 and len(test_perms) == 8
    assert len(train) == 1536 and len(test) == 768
    assert {e.tokens for e in train}.isdisjoint({e.tokens for e in test})
    assert sum(e.query_seen for e in test) / len(test) == 0.75
    assert all(0 <= e.target < 4 for e in test)


def test_trained_permutation_core_generalizes_to_unseen_permutations():
    model, cfg = InContextPermutationCore.load(
        ROOT / "results/hangul_core/e22_permutation_induction/seed0.pt"
    )
    assert cfg["n_parameters"] == 68420 and model.n_parameters == 68420
    _train, test_perms = permutation_split(n_states=4, train_count=16)
    test = build_permutation_episodes(test_perms)
    tokens = torch.tensor([e.tokens for e in test])
    target = torch.tensor([e.target for e in test])
    with torch.inference_mode():
        accuracy = float((model(tokens).argmax(-1) == target).float().mean())
    assert accuracy > 0.99
    unseen = [i for i, e in enumerate(test) if not e.query_seen]
    with torch.inference_mode():
        unseen_acc = float((model(tokens[unseen]).argmax(-1) == target[unseen]).float().mean())
    assert unseen_acc > 0.98


def test_n6_sampled_episode_split_and_heldout_checkpoint():
    train_perms, test_perms = permutation_split(n_states=6, train_count=600)
    assert len(train_perms) == 600 and len(test_perms) == 120
    train = build_sampled_permutation_episodes(train_perms, n_states=6, orders_per_pair=1, seed=101)
    test = build_sampled_permutation_episodes(test_perms, n_states=6, orders_per_pair=1, seed=202)
    assert len(train) == 21600 and len(test) == 4320
    assert {e.tokens for e in train}.isdisjoint({e.tokens for e in test})
    model, cfg = InContextPermutationCore.load(
        ROOT / "results/hangul_core/e25_permutation_induction_n6/seed0.pt"
    )
    assert cfg["n_parameters"] == 69190 and model.n_parameters == 69190
    tokens = torch.tensor([e.tokens for e in test])
    target = torch.tensor([e.target for e in test])
    with torch.inference_mode():
        assert float((model(tokens).argmax(-1) == target).float().mean()) == 1.0
