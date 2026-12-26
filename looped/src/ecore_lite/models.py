"""Small architectural probes for E-CoRe-lite.

None of these classes is a faithful reimplementation of a published model.
They are deliberately small, transparent baselines for asking whether a
mechanism survives a controlled test on CPU:

* ``UnrolledTransformer``: distinct layers, no weight sharing.
* ``LoopedTransformer``: one weight-tied block applied for several passes,
  optionally with a sparse mixture-of-experts FFN per pass.
* ``RLTLite``: a compact recurrent-transition baseline in the spirit of the
  Recurrent Looped Transformer (causal encoder + state carried token to token).

The RLT-lite class is an independent, simplified implementation. It is not the
official code and omits several details (e.g. sliding-window decoder attention
and state replay).
"""
from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------
class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d_model))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.weight


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        if d_model % n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        causal = torch.triu(
            torch.ones(t, t, device=x.device, dtype=torch.bool), diagonal=1
        )
        scores = scores.masked_fill(causal, float("-inf"))
        attn = scores.softmax(dim=-1)
        y = (attn @ v).transpose(1, 2).reshape(b, t, d)
        return self.proj(y)


class CrossAttention(nn.Module):
    """Multi-head attention from a single query position to a prefix."""

    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.kv_proj = nn.Linear(d_model, 2 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(
        self, q_in: torch.Tensor, kv: torch.Tensor, *, return_attn: bool = False
    ):
        # q_in: [B, D], kv: [B, T, D]
        b, t, d = kv.shape
        q = self.q_proj(q_in).view(b, 1, self.n_heads, self.head_dim).transpose(1, 2)
        k, v = self.kv_proj(kv).chunk(2, dim=-1)
        k = k.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attn = scores.softmax(dim=-1)
        y = (attn @ v).transpose(1, 2).reshape(b, d)
        out = self.out_proj(y)
        if return_attn:
            return out, attn
        return out


class DenseFFN(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x)))


class SparseMoEFFN(nn.Module):
    """Token-wise top-k mixture of small FFN experts.

    We return a Switch-style load-balancing auxiliary loss.  The auxiliary is
    always computed, so callers can include it in the training objective.
    """

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        n_experts: int = 4,
        top_k: int = 1,
        router_z_loss: float = 1e-3,
    ):
        super().__init__()
        if not (1 <= top_k <= n_experts):
            raise ValueError("top_k must be in [1, n_experts]")
        self.n_experts = n_experts
        self.top_k = top_k
        self.router_z_loss = router_z_loss
        self.router = nn.Linear(d_model, n_experts, bias=False)
        self.experts = nn.ModuleList(
            [DenseFFN(d_model, d_ff) for _ in range(n_experts)]
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b, t, d = x.shape
        flat = x.reshape(-1, d)
        logits = self.router(flat)
        probs = logits.softmax(dim=-1)
        top_val, top_idx = torch.topk(probs, self.top_k, dim=-1)
        top_val = top_val / top_val.sum(dim=-1, keepdim=True).clamp_min(1e-12)

        out = torch.zeros_like(flat)
        for e, expert in enumerate(self.experts):
            selected = top_idx.eq(e)  # [N, top_k]
            rows = selected.any(dim=-1)
            if rows.any():
                weight = (top_val * selected.to(top_val.dtype)).sum(
                    dim=-1, keepdim=True
                )[rows]
                out[rows] = out[rows] + expert(flat[rows]) * weight

        # Switch-style load balance and router z-loss.
        hard = top_idx[:, 0]
        frac = F.one_hot(hard, self.n_experts).float().mean(dim=0)
        aux = self.n_experts * (frac * probs.mean(dim=0)).sum()
        aux = aux + self.router_z_loss * logits.pow(2).mean()
        return out.view(b, t, d), aux


class TransformerBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        *,
        moe: bool = False,
        n_experts: int = 4,
        top_k: int = 1,
    ):
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads)
        self.norm2 = RMSNorm(d_model)
        self.ffn: nn.Module
        if moe:
            self.ffn = SparseMoEFFN(d_model, d_ff, n_experts=n_experts, top_k=top_k)
        else:
            self.ffn = DenseFFN(d_model, d_ff)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        x = x + self.attn(self.norm1(x))
        if isinstance(self.ffn, SparseMoEFFN):
            y, aux = self.ffn(self.norm2(x))
        else:
            y, aux = self.ffn(self.norm2(x)), None
        return x + y, aux


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------
# Sequence-level baselines
# ---------------------------------------------------------------------------
class UnrolledTransformer(nn.Module):
    """A conventional causal transformer with distinct blocks."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 96,
        n_heads: int = 4,
        d_ff: int = 192,
        depth: int = 8,
        max_pos: int = 64,
        out_dim: int = 5,
    ):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model, padding_idx=vocab_size - 1)
        self.pos_emb = nn.Embedding(max_pos, d_model)
        self.blocks = nn.ModuleList(
            [TransformerBlock(d_model, n_heads, d_ff) for _ in range(depth)]
        )
        self.norm = RMSNorm(d_model)
        self.head = nn.Linear(d_model, out_dim)
        nn.init.normal_(self.tok_emb.weight, std=0.02)
        nn.init.normal_(self.pos_emb.weight, std=0.02)

    def forward(
        self,
        tokens: torch.Tensor,
        query_pos: torch.Tensor,
        *_,
        return_sequence_logits: bool = False,
        **__,
    ):
        b, t = tokens.shape
        x = self.tok_emb(tokens)
        x = x + self.pos_emb(torch.arange(t, device=tokens.device))
        for block in self.blocks:
            x, _ = block(x)
        h = self.norm(x[torch.arange(b, device=tokens.device), query_pos])
        out = self.head(h)
        if return_sequence_logits:
            return out, None, self.head(self.norm(x))
        return out, None


class LoopedTransformer(nn.Module):
    """One shared causal block applied repeatedly.

    A learned per-pass embedding is added before each pass.  With
    ``moe=True`` the block's FFN is a top-1 sparse mixture, so different
    passes can route through different experts while keeping active FFN
    compute comparable to the dense block.
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 96,
        n_heads: int = 4,
        d_ff: int = 192,
        loops: int = 8,
        max_pos: int = 64,
        *,
        moe: bool = False,
        n_experts: int = 4,
        loop_embedding: bool = True,
        out_dim: int = 5,
    ):
        super().__init__()
        self.loops = loops
        self.d_model = d_model
        self.tok_emb = nn.Embedding(vocab_size, d_model, padding_idx=vocab_size - 1)
        self.pos_emb = nn.Embedding(max_pos, d_model)
        self.block = TransformerBlock(
            d_model,
            n_heads,
            d_ff,
            moe=moe,
            n_experts=n_experts,
        )
        self.loop_embedding = nn.Embedding(loops, d_model) if loop_embedding else None
        if self.loop_embedding is not None:
            nn.init.normal_(self.loop_embedding.weight, std=0.02)
        self.norm = RMSNorm(d_model)
        self.head = nn.Linear(d_model, out_dim)
        nn.init.normal_(self.tok_emb.weight, std=0.02)
        nn.init.normal_(self.pos_emb.weight, std=0.02)

    def forward(
        self,
        tokens: torch.Tensor,
        query_pos: torch.Tensor,
        *,
        steps: Optional[int] = None,
        return_all: bool = False,
    ):
        b, t = tokens.shape
        n_steps = self.loops if steps is None else steps
        x = self.tok_emb(tokens) + self.pos_emb(torch.arange(t, device=tokens.device))
        rows = torch.arange(b, device=tokens.device)
        logits_each: list[torch.Tensor] = []
        aux_total: Optional[torch.Tensor] = None
        for r in range(n_steps):
            if self.loop_embedding is not None:
                idx = min(r, self.loops - 1)  # do not index past the trained passes
                x = x + self.loop_embedding.weight[idx]
            x, aux = self.block(x)
            if aux is not None:
                aux_total = aux if aux_total is None else aux_total + aux
            if return_all:
                logits_each.append(self.head(self.norm(x[rows, query_pos])))
        logits = self.head(self.norm(x[rows, query_pos]))
        if return_all:
            return logits_each, aux_total
        return logits, aux_total


class RLTLite(nn.Module):
    """Compact recurrent-transition baseline inspired by RLT.

    A causal encoder produces representations e[1:T].  A decoder state s_t is
    initialized once and updated for every token:

        u_t = e_t + alpha * gate([e_t, RMSNorm(s_{t-1})]) * W_s RMSNorm(s_{t-1})
        s_t = CrossAttnDecoder(u_t, e[<=t])

    The readout at the QUERY token is trained to predict the final symbol.
    Unlike the looped baseline, recurrence runs *across tokens*, so the state
    path grows with sequence length.  Each token needs one sequential update
    at inference/training, which is the price of this inductive bias.
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 64,
        n_heads: int = 4,
        d_ff: int = 128,
        max_pos: int = 64,
        *,
        n_enc_layers: int = 1,
        alpha: float = 0.1,
        gate_bias_init: float = 0.0,
        init_scale: float = 1.0,
        state_norm_mode: str = "none",
        out_dim: int = 5,
        decoder_loops: int = 1,
    ):
        super().__init__()
        if state_norm_mode not in ("none", "carry"):
            raise ValueError("state_norm_mode must be 'none' or 'carry'")
        if init_scale <= 0:
            raise ValueError("init_scale must be positive")
        if decoder_loops < 1:
            raise ValueError("decoder_loops must be >= 1")
        self.d_model = d_model
        self.out_dim = out_dim
        self.alpha = alpha
        self.decoder_loops = decoder_loops
        self.state_norm_mode = state_norm_mode
        self.tok_emb = nn.Embedding(vocab_size, d_model, padding_idx=vocab_size - 1)
        self.pos_emb = nn.Embedding(max_pos, d_model)
        self.enc_blocks = nn.ModuleList(
            [TransformerBlock(d_model, n_heads, d_ff) for _ in range(n_enc_layers)]
        )
        self.s_star = nn.Parameter(torch.zeros(d_model))
        self.state_norm = RMSNorm(d_model)
        self.merge_gate = nn.Linear(2 * d_model, d_model)
        self.merge_state = nn.Linear(d_model, d_model, bias=False)
        self.dec_norm1 = RMSNorm(d_model)
        self.dec_cross = CrossAttention(d_model, n_heads)
        self.dec_norm2 = RMSNorm(d_model)
        self.dec_ffn = DenseFFN(d_model, d_ff)
        self.norm_out = RMSNorm(d_model)
        self.head = nn.Linear(d_model, out_dim)
        nn.init.normal_(self.tok_emb.weight, std=0.02)
        nn.init.normal_(self.pos_emb.weight, std=0.02)
        # Optional stabilization knobs. Their defaults reproduce the original
        # width-128 runs (same initialization and parameter shapes).
        if init_scale != 1.0:
            with torch.no_grad():
                for module in self.modules():
                    if isinstance(module, nn.Linear):
                        module.weight.mul_(init_scale)
                    elif isinstance(module, nn.Embedding):
                        module.weight.mul_(init_scale)
        if gate_bias_init != 0.0:
            with torch.no_grad():
                self.merge_gate.bias.fill_(gate_bias_init)
        # "carry" applies a learned RMSNorm to the decoder state after every
        # token. It keeps the recurrent carrier at a fixed scale. The module is
        # omitted in the baseline to preserve the original checkpoint exactly.
        self.carry_norm = (
            RMSNorm(d_model) if state_norm_mode == "carry" else None
        )

    def forward(
        self,
        tokens: torch.Tensor,
        query_pos: torch.Tensor,
        *,
        return_diagnostics: bool = False,
        return_sequence_logits: bool = False,
        **_,
    ):
        b, t = tokens.shape
        device = tokens.device
        x = self.tok_emb(tokens)
        x = x + self.pos_emb(torch.arange(t, device=device))
        for block in self.enc_blocks:
            x, _ = block(x)
        enc = x

        state = self.s_star.expand(b, self.d_model).clone()
        out = state.new_zeros((b, self.out_dim))
        remaining = torch.ones(b, dtype=torch.bool, device=device)
        t_max = int(query_pos.max().item()) + 1
        sequence_logits: list[torch.Tensor] = []
        diag: Optional[dict[str, list[Optional[torch.Tensor]]]] = None
        if return_diagnostics:
            diag = {
                "gate_mean": [],
                "gate_var": [],
                "gate_sat_lo": [],
                "gate_sat_hi": [],
                "state_l2": [],
                "state_cos": [],
                "attn_entropy": [],
                "attn_entropy_norm": [],
                "attn_max": [],
                "update_to_e_ratio": [],
            }
        for step in range(t_max):
            previous_state = state
            r = self.state_norm(state)
            e_t = enc[:, step]
            gate = torch.sigmoid(
                self.merge_gate(torch.cat([e_t, r], dim=-1))
            )
            merge_update = self.alpha * gate * self.merge_state(r)
            u = e_t + merge_update
            # decoder_loops=1 is the original single decoder block.  Values 2..4
            # apply the same decoder block (shared weights) repeatedly to the
            # token state, as an explicitly optional depth-loop ablation.
            x_dec = u
            for _ in range(self.decoder_loops):
                cross_out, attn = self.dec_cross(
                    self.dec_norm1(x_dec), enc[:, : step + 1], return_attn=True
                )
                a = x_dec + cross_out
                x_dec = a + self.dec_ffn(self.dec_norm2(a))
            state = x_dec
            if self.carry_norm is not None:
                state = self.carry_norm(state)
            if diag is not None:
                with torch.no_grad():
                    gd = gate.detach()
                    diag["gate_mean"].append(gd.mean(dim=-1))
                    diag["gate_var"].append(gd.var(dim=-1, unbiased=False))
                    diag["gate_sat_lo"].append((gd < 0.05).float().mean(dim=-1))
                    diag["gate_sat_hi"].append((gd > 0.95).float().mean(dim=-1))
                    diag["state_l2"].append(state.detach().norm(dim=-1))
                    if step == 0:
                        diag["state_cos"].append(None)
                    else:
                        diag["state_cos"].append(
                            F.cosine_similarity(
                                previous_state.detach(),
                                state.detach(),
                                dim=-1,
                                eps=1e-8,
                            )
                        )
                    # attn: [B, H, prefix]. Entropy is in nats.
                    attn_d = attn.detach().clamp_min(1e-12)
                    entropy = -(attn_d * attn_d.log()).sum(dim=-1).mean(dim=-1)
                    diag["attn_entropy"].append(entropy)
                    diag["attn_entropy_norm"].append(
                        entropy / math.log(step + 1) if step > 0 else None
                    )
                    diag["attn_max"].append(attn.detach().amax(dim=-1).mean(dim=-1))
                    diag["update_to_e_ratio"].append(
                        merge_update.detach().norm(dim=-1)
                        / e_t.detach().norm(dim=-1).clamp_min(1e-8)
                    )
            if return_sequence_logits:
                sequence_logits.append(self.head(self.norm_out(state)))
            done = remaining & (query_pos == step)
            if done.any():
                # Only the state after processing the QUERY token is read out.
                logits = self.head(self.norm_out(state[done]))
                out[done] = logits
                remaining = remaining & ~done
            if not remaining.any():
                break
        seq_logits = torch.stack(sequence_logits, dim=1) if return_sequence_logits else None
        if diag is not None and seq_logits is not None:
            return out, None, diag, seq_logits
        if diag is not None:
            return out, None, diag
        if seq_logits is not None:
            return out, None, seq_logits
        return out, None


def build_model(
    kind: str,
    vocab_size: int,
    *,
    d_model: int = 96,
    n_heads: int = 4,
    d_ff: int = 192,
    loops: int = 8,
    n_experts: int = 4,
    max_pos: int = 64,
    gate_bias_init: float = 0.0,
    init_scale: float = 1.0,
    state_norm_mode: str = "none",
    out_dim: int = 5,
    decoder_loops: int = 1,
) -> nn.Module:
    kind = kind.lower()
    if kind == "ffn":
        return UnrolledTransformer(
            vocab_size,
            d_model=d_model,
            n_heads=n_heads,
            d_ff=d_ff,
            depth=loops,
            max_pos=max_pos,
            out_dim=out_dim,
        )
    if kind == "looped":
        return LoopedTransformer(
            vocab_size,
            d_model=d_model,
            n_heads=n_heads,
            d_ff=d_ff,
            loops=loops,
            max_pos=max_pos,
            out_dim=out_dim,
        )
    if kind == "looped_moe":
        return LoopedTransformer(
            vocab_size,
            d_model=d_model,
            n_heads=n_heads,
            d_ff=d_ff,
            loops=loops,
            max_pos=max_pos,
            moe=True,
            n_experts=n_experts,
            out_dim=out_dim,
        )
    if kind == "rlt":
        return RLTLite(
            vocab_size,
            d_model=d_model,
            n_heads=n_heads,
            d_ff=d_ff,
            max_pos=max_pos,
            gate_bias_init=gate_bias_init,
            init_scale=init_scale,
            state_norm_mode=state_norm_mode,
            out_dim=out_dim,
            decoder_loops=decoder_loops,
        )
    raise ValueError(f"unknown model kind: {kind}")
