import torch
import torch.nn.functional as F

from ecore_lite.models import (
    LoopedTransformer,
    RLTLite,
    UnrolledTransformer,
    build_model,
    count_parameters,
)
from ecore_lite.permutation_task import PermutationTask


def _batch():
    task = PermutationTask()
    b = task.sample(8, 1, 6, generator=torch.Generator().manual_seed(1))
    return task, b


def test_all_models_forward_and_backward():
    task, b = _batch()
    for kind in ["ffn", "looped", "looped_moe", "rlt"]:
        torch.manual_seed(0)
        model = build_model(kind, task.vocab_size, d_model=32, d_ff=64, loops=4, n_experts=3)
        logits, aux = model(b.tokens, b.query_pos)
        assert logits.shape == (8, 5)
        assert torch.isfinite(logits).all()
        loss = F.cross_entropy(logits, b.target)
        if aux is not None:
            loss = loss + 0.01 * aux
        loss.backward()
        assert all(p.grad is not None for p in model.parameters() if p.requires_grad)


def test_looped_return_all_and_parameter_sharing():
    task, b = _batch()
    m = LoopedTransformer(task.vocab_size, d_model=32, n_heads=4, d_ff=64, loops=4)
    outs, aux = m(b.tokens, b.query_pos, return_all=True)
    assert len(outs) == 4
    last, aux2 = m(b.tokens, b.query_pos)
    torch.testing.assert_close(outs[-1], last)
    # One block, not four: the unrolled model has more parameters.
    plain = UnrolledTransformer(task.vocab_size, d_model=32, n_heads=4, d_ff=64, depth=4)
    assert count_parameters(m) < count_parameters(plain)


def test_moe_aux_is_finite_and_router_has_gradients():
    task, b = _batch()
    m = build_model(
        "looped_moe", task.vocab_size, d_model=32, d_ff=64, loops=3, n_experts=3
    )
    logits, aux = m(b.tokens, b.query_pos)
    assert aux is not None and torch.isfinite(aux)
    F.cross_entropy(logits, b.target).backward()
    assert m.block.ffn.router.weight.grad is not None


def test_rlt_gradient_reaches_merge_parameters():
    task, b = _batch()
    m = RLTLite(task.vocab_size, d_model=32, n_heads=4, d_ff=64)
    logits, _ = m(b.tokens, b.query_pos)
    F.cross_entropy(logits, b.target).backward()
    for p in [m.merge_gate.weight, m.merge_state.weight, m.s_star]:
        assert p.grad is not None and torch.isfinite(p.grad).all()
