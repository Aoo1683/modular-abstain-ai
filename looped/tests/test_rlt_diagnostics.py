import math

import torch

from ecore_lite.models import RLTLite, build_model
from ecore_lite.permutation_task import PermutationTask
from ecore_lite.rlt_diagnostics import gradient_norms, summarize_trace, trace_probe


def test_diagnostic_forward_is_identical_to_default_and_trace_is_finite():
    task = PermutationTask()
    batch = task.sample(6, 4, 4, generator=torch.Generator().manual_seed(3))
    torch.manual_seed(11)
    model = RLTLite(task.vocab_size, d_model=32, d_ff=64, max_pos=32)
    logits, aux = model(batch.tokens, batch.query_pos)
    traced_logits, traced_aux, raw = model(
        batch.tokens, batch.query_pos, return_diagnostics=True
    )
    torch.testing.assert_close(logits, traced_logits)
    assert aux is None and traced_aux is None
    summary = summarize_trace(raw)
    assert summary["n_steps"] == 6  # start + 4 operations + query
    assert summary["n_examples"] == 6
    assert raw["state_cos"][0] is None
    assert math.isfinite(summary["aggregate"]["gate_mean_mean_over_steps"])
    assert math.isfinite(summary["aggregate"]["state_cos_mean"])
    assert summary["aggregate"]["attn_max_mean"] <= 1.0
    assert summary["aggregate"]["attn_entropy_last"] >= 0.0
    traced_logits.sum().backward()
    assert model.merge_gate.weight.grad is not None


def test_default_initialization_matches_legacy_constructor():
    task = PermutationTask()
    torch.manual_seed(9)
    legacy = RLTLite(task.vocab_size, d_model=32, d_ff=64)
    torch.manual_seed(9)
    explicit = RLTLite(
        task.vocab_size,
        d_model=32,
        d_ff=64,
        init_scale=1.0,
        gate_bias_init=0.0,
        state_norm_mode="none",
    )
    assert list(legacy.state_dict()) == list(explicit.state_dict())
    for left, right in zip(legacy.state_dict().values(), explicit.state_dict().values()):
        assert torch.equal(left, right)
    assert explicit.carry_norm is None


def test_stabilization_knobs_are_isolated_and_have_expected_effect():
    task = PermutationTask()
    batch = task.sample(4, 6, 6, generator=torch.Generator().manual_seed(4))
    torch.manual_seed(5)
    base = RLTLite(task.vocab_size, d_model=32, d_ff=64)
    torch.manual_seed(5)
    bias = RLTLite(task.vocab_size, d_model=32, d_ff=64, gate_bias_init=2.0)
    assert torch.allclose(bias.merge_gate.bias, torch.full_like(bias.merge_gate.bias, 2.0))
    # Same random draws and shapes: only the gate bias differs.
    for (name_a, p_a), (name_b, p_b) in zip(
        base.named_parameters(), bias.named_parameters()
    ):
        assert name_a == name_b
        if name_a == "merge_gate.bias":
            assert not torch.equal(p_a, p_b)
        else:
            assert torch.equal(p_a, p_b)
    torch.manual_seed(5)
    carry = RLTLite(
        task.vocab_size, d_model=32, d_ff=64, state_norm_mode="carry"
    )
    assert carry.carry_norm is not None
    with torch.no_grad():
        _, _, raw = carry(batch.tokens, batch.query_pos, return_diagnostics=True)
    # Learned gain initializes to 1: RMSNorm makes every state's L2 norm sqrt(d).
    for values in raw["state_l2"]:
        torch.testing.assert_close(
            values, torch.full_like(values, math.sqrt(32)), atol=1e-4, rtol=1e-4
        )

    torch.manual_seed(5)
    scaled = RLTLite(task.vocab_size, d_model=32, d_ff=64, init_scale=0.5)
    torch.testing.assert_close(
        scaled.tok_emb.weight, base.tok_emb.weight * 0.5
    )
    torch.testing.assert_close(
        scaled.enc_blocks[0].attn.qkv.weight, base.enc_blocks[0].attn.qkv.weight * 0.5
    )
    # The gate bias remains zero under an isolated init-scale change.
    assert torch.equal(scaled.merge_gate.bias, base.merge_gate.bias)


def test_gradient_norms_and_probe_helper():
    task = PermutationTask()
    torch.manual_seed(0)
    model = build_model("rlt", task.vocab_size, d_model=32, d_ff=64, max_pos=32)
    batch = task.sample(8, 1, 6, generator=torch.Generator().manual_seed(1))
    logits, _ = model(batch.tokens, batch.query_pos)
    logits.square().mean().backward()
    stats = gradient_norms(model)
    assert stats["all_finite"]
    assert stats["total_l2"] > 0
    assert stats["groups_l2"]["cross_attention"] > 0
    assert stats["groups_l2"]["merge_gate"] > 0
    probe = trace_probe(model, task, 8, examples=4, device="cpu")
    assert probe["n_examples"] == 4 and probe["n_steps"] == 10
    assert model.training  # helper restores mode


def test_sequence_logits_extension_for_causal_language_modelling():
    task = PermutationTask()
    tokens = torch.randint(0, task.vocab_size, (3, 12))
    query_pos = torch.full((3,), 11, dtype=torch.long)
    for kind, kwargs in (
        ("rlt", {"d_model": 32, "d_ff": 64, "max_pos": 32}),
        ("ffn", {"d_model": 32, "d_ff": 64, "loops": 2, "max_pos": 32}),
    ):
        torch.manual_seed(2)
        model = build_model(kind, task.vocab_size, out_dim=task.vocab_size, **kwargs)
        out, aux, seq = model(
            tokens, query_pos, return_sequence_logits=True
        )
        assert out.shape == (3, task.vocab_size)
        assert seq.shape == (3, 12, task.vocab_size)
        torch.testing.assert_close(out, seq[:, -1])
        assert aux is None
        loss = torch.nn.functional.cross_entropy(
            seq.reshape(-1, task.vocab_size), tokens.reshape(-1)
        )
        loss.backward()
        assert model.head.weight.grad is not None


def test_optional_weight_tied_decoder_loops_do_not_add_parameters():
    task = PermutationTask()
    batch = task.sample(4, 5, 5, generator=torch.Generator().manual_seed(6))
    torch.manual_seed(4)
    single = RLTLite(task.vocab_size, d_model=32, d_ff=64, decoder_loops=1)
    torch.manual_seed(4)
    doubled = RLTLite(task.vocab_size, d_model=32, d_ff=64, decoder_loops=2)
    assert sum(p.numel() for p in single.parameters()) == sum(
        p.numel() for p in doubled.parameters()
    )
    assert list(single.state_dict()) == list(doubled.state_dict())
    for name, value in single.state_dict().items():
        assert torch.equal(value, doubled.state_dict()[name])
    with torch.no_grad():
        out_single, _ = single(batch.tokens, batch.query_pos)
        out_double, _ = doubled(batch.tokens, batch.query_pos)
    assert out_single.shape == out_double.shape == (4, 5)
    assert not torch.equal(out_single, out_double)
    out_double, _ = doubled(batch.tokens, batch.query_pos)
    out_double.sum().backward()
    assert doubled.dec_ffn.fc1.weight.grad is not None
    assert doubled.merge_gate.weight.grad is not None
