"""Learned reasoning cores for HANGUL-CORE v0.

Both cores consume only grounded integer symbols from the knowledge layer
(start state id, operation ids) and predict the state after every operation.
They never receive Korean strings, a tokenizer vocabulary or an English prompt.

* ``GRUStateCore`` -- gated recurrent state transition core.
* ``RLTStateCore`` -- token-state recurrence built from the RLT-lite block.
"""
from __future__ import annotations

from typing import Any, Optional

import torch
import torch.nn as nn

from ecore_lite.models import RLTLite


def count_parameters(module: nn.Module) -> int:
    return int(sum(p.numel() for p in module.parameters() if p.requires_grad))


class GRUStateCore(nn.Module):
    """Small GRU over operation symbols with start-state-conditioned memory."""

    core_type = "gru"

    def __init__(
        self,
        n_states: int,
        n_operations: int,
        *,
        d_model: int = 64,
        hidden_size: int = 128,
        num_layers: int = 1,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.n_states = int(n_states)
        self.n_operations = int(n_operations)
        self.d_model = int(d_model)
        self.hidden_size = int(hidden_size)
        self.num_layers = int(num_layers)
        self.start_embedding = nn.Embedding(n_states, d_model)
        self.operation_embedding = nn.Embedding(n_operations, d_model)
        self.start_projection = nn.Linear(d_model, self.num_layers * hidden_size)
        self.gru = nn.GRU(
            d_model,
            hidden_size,
            num_layers=self.num_layers,
            batch_first=True,
            dropout=dropout if self.num_layers > 1 else 0.0,
        )
        self.readout = nn.Linear(hidden_size, n_states)

    def forward(
        self,
        start_state: torch.Tensor,
        op_ids: torch.Tensor,
        lengths: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        b = op_ids.shape[0]
        if lengths is None:
            lengths = torch.full(
                (b,), op_ids.shape[1], dtype=torch.long, device=op_ids.device
            )
        h0 = torch.tanh(self.start_projection(self.start_embedding(start_state.long())))
        h0 = h0.view(b, self.num_layers, self.hidden_size).permute(1, 0, 2).contiguous()
        out, _ = self.gru(self.operation_embedding(op_ids.long()), h0)
        return self.readout(out)  # [B, L, n_states]

    def describe(self) -> dict[str, Any]:
        return {
            "core_type": self.core_type,
            "n_states": self.n_states,
            "n_operations": self.n_operations,
            "d_model": self.d_model,
            "hidden_size": self.hidden_size,
            "num_layers": self.num_layers,
            "n_parameters": count_parameters(self),
        }


class RLTStateCore(nn.Module):
    """Token-state recurrent core using the RLT-lite encoder + carried state.

    Input token sequence is ``[start_state_token, op_1, ..., op_L]`` where
    state tokens are ``0..S-1`` and op tokens are ``S..S+O-1``.  A fresh
    ``RLTLite`` instance is trained from random initialization for this task;
    no old ecore_lite checkpoint is loaded.
    """

    core_type = "rlt"

    def __init__(
        self,
        n_states: int,
        n_operations: int,
        *,
        d_model: int = 64,
        n_heads: int = 4,
        d_ff: int = 128,
        max_pos: int = 32,
        init_scale: float = 0.5,
        gate_bias_init: float = 0.0,
        state_norm_mode: str = "none",
    ):
        super().__init__()
        if max_pos < 2:
            raise ValueError("max_pos must be >= 2")
        self.n_states = int(n_states)
        self.n_operations = int(n_operations)
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.d_ff = int(d_ff)
        self.max_pos = int(max_pos)
        self.pad_id = n_states + n_operations
        self.vocab_size = self.pad_id + 1  # padding id is the last id
        self.rlt = RLTLite(
            self.vocab_size,
            d_model=d_model,
            n_heads=n_heads,
            d_ff=d_ff,
            max_pos=max_pos,
            gate_bias_init=gate_bias_init,
            init_scale=init_scale,
            state_norm_mode=state_norm_mode,
            out_dim=n_states,
        )

    def forward(
        self,
        start_state: torch.Tensor,
        op_ids: torch.Tensor,
        lengths: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        b, lmax = op_ids.shape
        device = op_ids.device
        if lengths is None:
            lengths = torch.full((b,), lmax, dtype=torch.long, device=device)
        if lmax + 1 > self.max_pos:
            raise ValueError(f"length {lmax}+1 exceeds max_pos={self.max_pos}")
        ids = torch.full((b, lmax + 1), self.pad_id, dtype=torch.long, device=device)
        ids[:, 0] = start_state.long()
        active = torch.arange(lmax, device=device).unsqueeze(0) < lengths.long().unsqueeze(1)
        op_tokens = self.n_states + op_ids.long()
        ids[:, 1:] = torch.where(
            active,
            op_tokens,
            torch.full_like(op_tokens, self.pad_id),
        )
        query_pos = torch.full((b,), lmax, dtype=torch.long, device=device)
        _, _, logits_by_step = self.rlt(
            ids, query_pos, return_sequence_logits=True
        )
        return logits_by_step[:, 1:, :]  # [B, L, n_states] after each operation

    def describe(self) -> dict[str, Any]:
        return {
            "core_type": self.core_type,
            "n_states": self.n_states,
            "n_operations": self.n_operations,
            "d_model": self.d_model,
            "n_heads": self.n_heads,
            "d_ff": self.d_ff,
            "max_pos": self.max_pos,
            "vocab_size": self.vocab_size,
            "n_parameters": count_parameters(self),
        }


def build_core(core_type: str, n_states: int, n_operations: int, **kwargs: Any) -> nn.Module:
    core_type = core_type.lower()
    if core_type == "gru":
        allowed = ("d_model", "hidden_size", "num_layers", "dropout")
        return GRUStateCore(n_states, n_operations, **{k: kwargs[k] for k in allowed if k in kwargs})
    if core_type == "rlt":
        allowed = (
            "d_model", "n_heads", "d_ff", "max_pos", "init_scale",
            "gate_bias_init", "state_norm_mode",
        )
        return RLTStateCore(n_states, n_operations, **{k: kwargs[k] for k in allowed if k in kwargs})
    raise ValueError(f"unknown core type: {core_type!r}")


__all__ = ["count_parameters", "GRUStateCore", "RLTStateCore", "build_core"]
