"""Expert-fused-weight LoRA for the top-24 Qwen4 core."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRAExperts(nn.Module):
    """Wrap Qwen4MoeTextExperts and add low-rank deltas per expert."""

    def __init__(self, base: nn.Module, rank: int = 8, alpha: float = 16.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        ne = int(base.num_experts)
        hidden = int(base.gate_up_proj.shape[2])
        inter2 = int(base.gate_up_proj.shape[1])
        inter = int(base.down_proj.shape[2])
        dev = base.gate_up_proj.device
        dt = base.gate_up_proj.dtype
        self.gu_A = nn.Parameter(torch.randn(ne, rank, hidden, device=dev, dtype=dt) * 0.01)
        self.gu_B = nn.Parameter(torch.zeros(ne, inter2, rank, device=dev, dtype=dt))
        self.down_A = nn.Parameter(torch.randn(ne, rank, inter, device=dev, dtype=dt) * 0.01)
        self.down_B = nn.Parameter(torch.zeros(ne, hidden, rank, device=dev, dtype=dt))
        self.scaling = alpha / rank

    def forward(self, hidden_states, top_k_index, top_k_weights):
        base = self.base
        final_hidden_states = torch.zeros_like(hidden_states)
        with torch.no_grad():
            expert_mask = torch.nn.functional.one_hot(
                top_k_index, num_classes=base.num_experts + 1
            )
            expert_mask = expert_mask.permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
        for expert_idx in expert_hit:
            expert_idx = int(expert_idx[0])
            if expert_idx == base.num_experts:
                continue
            top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
            current_state = hidden_states[token_idx]
            gu = F.linear(current_state, base.gate_up_proj[expert_idx])
            gu = gu + F.linear(F.linear(current_state, self.gu_A[expert_idx]), self.gu_B[expert_idx]) * self.scaling
            gate, up = gu.chunk(2, dim=-1)
            current_hidden_states = base.act_fn(gate) * up
            dn = F.linear(current_hidden_states, base.down_proj[expert_idx])
            dn = dn + F.linear(
                F.linear(current_hidden_states, self.down_A[expert_idx]),
                self.down_B[expert_idx],
            ) * self.scaling
            current_hidden_states = dn * top_k_weights[token_idx, top_k_pos, None]
            final_hidden_states.index_add_(
                0, token_idx, current_hidden_states.to(final_hidden_states.dtype)
            )
        return final_hidden_states


def add_expert_lora(model: nn.Module, rank: int = 8, alpha: float = 16.0) -> list[str]:
    targets = []
    for i, layer in enumerate(model.model.layers):
        old = layer.mlp.experts
        if isinstance(old, LoRAExperts):
            continue
        layer.mlp.experts = LoRAExperts(old, rank=rank, alpha=alpha)
        targets.append(f"model.layers.{i}.mlp.experts")
    return targets


def expert_lora_params(model: nn.Module):
    return [p for p in model.parameters() if p.requires_grad]
