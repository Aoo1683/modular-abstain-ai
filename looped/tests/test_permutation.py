import torch

from ecore_lite.permutation_task import PermutationTask, make_generators


def test_generators_are_valid_permutations():
    p = make_generators(5, 4, family="adjacent_swaps")
    assert p.shape == (4, 5)
    assert sorted(p[0].tolist()) == list(range(5))
    assert p[0].tolist() == [1, 0, 2, 3, 4]
    r = make_generators(5, 4, family="random", seed=3)
    assert r.shape == (4, 5)
    assert len({tuple(x.tolist()) for x in r}) == 4


def test_target_matches_explicit_composition():
    task = PermutationTask(n_symbols=5, n_ops=4, family="adjacent_swaps")
    gen = torch.Generator().manual_seed(5)
    batch = task.sample(64, 1, 7, generator=gen)
    for row in range(64):
        start = int(batch.tokens[row, 0])
        state = start
        for step in range(int(batch.lengths[row])):
            token = int(batch.tokens[row, step + 1])
            op = token - task.op_offset
            state = int(task.generators[op, state])
        assert state == int(batch.target[row])
        assert int(batch.tokens[row, batch.query_pos[row]]) == task.query_token
        # Nothing but padding follows the query token.
        assert torch.all(
            batch.tokens[row, batch.query_pos[row] + 1 :] == task.pad_token
        )


def test_fixed_length_sampling():
    task = PermutationTask()
    b = task.sample(17, 99, 99, fixed_length=3, generator=torch.Generator().manual_seed(0))
    assert b.tokens.shape == (17, 5)
    assert torch.all(b.lengths == 3)
    assert torch.all(b.query_pos == 4)
