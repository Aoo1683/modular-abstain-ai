"""Layer-streaming forward for the local Qwen4-35B-A3B core.

The local Qwen4 checkpoint is missing only the 20B n-gram embedding shards
(layers.1.ple.ple_embedding.ngram_embedding.*).  The actual 35B language core
is complete.  This module loads the full core on a single 16GB GPU by keeping
one decoder layer in VRAM at a time; layers are loaded from safetensors on
demand through forward pre-hooks and returned to meta after their forward.

PLE is disabled (ple_layer_ids=[]), which is equivalent to zero n-gram input:
the PLE key/value projections and residual gates are fed zero embeddings, so
their contribution is zero.  This is an explicit ablation, not the original
published forward path.
"""
from __future__ import annotations

import copy
import json
import os
import time
from pathlib import Path
from typing import Optional

import torch
from safetensors import safe_open
from transformers import AutoConfig, Qwen4MoeForCausalLM
from transformers.utils import logging as hf_logging
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextRotaryEmbedding
from transformers.masking_utils import (
    create_compression_mask,
    create_recurrent_attention_mask,
)

hf_logging.set_verbosity_error()


def checkpoint_key(model_key: str) -> str:
    if model_key.startswith("model."):
        return "model.language_model." + model_key[len("model.") :]
    if model_key == "lm_head.weight":
        return "lm_head.weight"
    raise KeyError(model_key)


class StreamedQwen4Core:
    def __init__(
        self,
        model_path: str | os.PathLike,
        *,
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        max_layers: Optional[int] = None,
        checkpoint_dir: str | os.PathLike | None = None,
    ):
        self.model_path = Path(model_path)
        self.device = torch.device(device)
        self.dtype = dtype
        config = AutoConfig.from_pretrained(
            str(self.model_path), trust_remote_code=True
        )
        text_cfg = copy.deepcopy(config.text_config)
        text_cfg.ple_layer_ids = []
        # transformers 5.27's automatic MoE dispatch queries memory_clock_rate,
        # which this ROCm torch build does not expose. Force the original eager
        # expert implementation instead.
        text_cfg._experts_implementation = "eager"
        # PyTorch ROCm 2.9.1's AOTriton SDPA path crashes (0xC0000005) on this
        # Qwen4 sparse-attention shape. Use the reference eager attention.
        text_cfg._attn_implementation = "eager"
        if max_layers is not None:
            text_cfg.num_hidden_layers = max_layers
            text_cfg.layer_types = text_cfg.layer_types[:max_layers]
            if getattr(text_cfg, "mlp_only_layers", None) is not None:
                text_cfg.mlp_only_layers = [
                    i for i in text_cfg.mlp_only_layers if i < max_layers
                ]
            text_cfg.mtp_num_hidden_layers = 0
        self.config = text_cfg
        self.max_layers = text_cfg.num_hidden_layers
        self.index = json.loads(
            (self.model_path / "model.safetensors.index.json").read_text(encoding="utf-8")
        )["weight_map"]
        self._handles: dict[str, object] = {}
        self.n_experts = int(text_cfg.num_experts)
        self.counts = torch.zeros(
            self.max_layers, self.n_experts, dtype=torch.float64
        )
        self.weight_sums = torch.zeros(
            self.max_layers, self.n_experts, dtype=torch.float64
        )
        self._counts_cpu = True
        self.layer_times: list[float] = []
        self.checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir else None
        self._save_checkpoints = self.checkpoint_dir is not None

        with torch.device("meta"):
            self.model = Qwen4MoeForCausalLM(text_cfg)
        self.model.eval()
        self._register_hooks()
        self._load_non_layers()

    # ------------------------------------------------------------------
    # Weight loading
    # ------------------------------------------------------------------
    def _handle(self, shard: str):
        if shard not in self._handles:
            self._handles[shard] = safe_open(
                str(self.model_path / shard), framework="pt", device="cpu"
            )
        return self._handles[shard]

    def _get(self, key: str) -> torch.Tensor:
        shard = self.index[key]
        t = self._handle(shard).get_tensor(key)
        return t.to(device=self.device, dtype=self.dtype)

    def _load_non_layers(self) -> None:
        state = {}
        for k in self.model.state_dict():
            if k.startswith("model.layers.") or k == "lm_head.weight":
                continue
            state[k] = self._get(checkpoint_key(k))
        self.model.load_state_dict(state, assign=True, strict=False)
        # rotary buffers are non-persistent and therefore stayed on meta.
        self.model.model.rotary_emb = Qwen4MoeTextRotaryEmbedding(self.config).to(
            device=self.device
        )
        # Load the lm_head only if needed? It is ~0.5B params and useful for
        # scoring; keep it on GPU (bf16 ~1 GiB).
        self.model.lm_head.weight = torch.nn.Parameter(
            self._get("lm_head.weight"), requires_grad=False
        )
        self._nonlayer_loaded = True

    def _load_layer(self, i: int) -> None:
        layer = self.model.model.layers[i]
        state = {}
        for name in layer.state_dict().keys():
            state[name] = self._get(checkpoint_key(f"model.layers.{i}.{name}"))
        layer.load_state_dict(state, assign=True, strict=True)

    # ------------------------------------------------------------------
    # Hooks: load layer before its forward, free after, record router usage
    # ------------------------------------------------------------------
    def _register_hooks(self) -> None:
        for i, layer in enumerate(self.model.model.layers):
            def pre(module, args, kwargs, i=i):
                self._layer_started = time.time()
                self._load_layer(i)

            def post(module, args, kwargs, output, i=i):
                dt = time.time() - self._layer_started
                self.layer_times.append(dt)
                if self._save_checkpoints and self.checkpoint_dir is not None:
                    self._save_progress(i, output)
                module.to("meta")
                torch.cuda.empty_cache()
                alloc = torch.cuda.memory_allocated() / 1e9
                reserved = torch.cuda.memory_reserved() / 1e9
                print(
                    f"layer {i:02d} load+forward {dt:.2f}s "
                    f"alloc={alloc:.2f}GB reserved={reserved:.2f}GB",
                    flush=True,
                )

            def gate_hook(module, inputs, output, i=i):
                indices = output[2].detach().reshape(-1)
                weights = output[1].detach().reshape(-1).float().cpu()
                self.counts[i] += torch.bincount(
                    indices.cpu(), minlength=self.n_experts
                ).double()
                self.weight_sums[i] += torch.zeros(
                    self.n_experts, dtype=torch.float64
                ).index_add_(0, indices.cpu(), weights.double())

            layer.register_forward_pre_hook(pre, with_kwargs=True)
            layer.register_forward_hook(post, with_kwargs=True)
            layer.mlp.gate.register_forward_hook(gate_hook)

    # ------------------------------------------------------------------
    # Durable progress: used because a 40-layer stream can crash inside ROCm.
    # ------------------------------------------------------------------
    def _save_progress(self, layer_idx: int, hidden: torch.Tensor) -> None:
        assert self.checkpoint_dir is not None
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        hp = self.checkpoint_dir / "hidden.pt"
        tmp = self.checkpoint_dir / "hidden.tmp"
        torch.save(hidden.detach().to("cpu"), tmp)
        os.replace(tmp, hp)
        cp = self.checkpoint_dir / "counts.pt"
        tmp = self.checkpoint_dir / "counts.tmp"
        torch.save(
            {
                "counts": self.counts.clone(),
                "weight_sums": self.weight_sums.clone(),
            },
            tmp,
        )
        os.replace(tmp, cp)
        pp = self.checkpoint_dir / "progress.json"
        tmp = self.checkpoint_dir / "progress.tmp"
        tmp.write_text(json.dumps({"last_layer": layer_idx}), encoding="utf-8")
        os.replace(tmp, pp)

    # ------------------------------------------------------------------
    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        checkpoint_dir: str | os.PathLike | None = None,
        **kwargs,
    ) -> torch.Tensor:
        """Run the full/partial streamed model (prefill only, no KV cache)."""
        if checkpoint_dir is not None:
            self.checkpoint_dir = Path(checkpoint_dir)
            self._save_checkpoints = True
        self.counts.zero_()
        self.weight_sums.zero_()
        self.layer_times.clear()
        input_ids = input_ids.to(self.device)
        with torch.no_grad():
            t0 = time.time()
            out = self.model.model(input_ids=input_ids, use_cache=False, **kwargs)
            elapsed = time.time() - t0
        print(f"streamed forward done in {elapsed:.1f}s", flush=True)
        return out.last_hidden_state

    def reset_checkpoint(self) -> None:
        if self.checkpoint_dir is None:
            return
        for name in ["hidden.pt", "counts.pt", "progress.json"]:
            p = self.checkpoint_dir / name
            if p.exists():
                p.unlink()

    def resume_forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Continue from the last completed decoder layer saved on disk."""
        if self.checkpoint_dir is None:
            raise ValueError("checkpoint_dir was not set")
        progress = json.loads(
            (self.checkpoint_dir / "progress.json").read_text(encoding="utf-8")
        )
        start_layer = int(progress["last_layer"]) + 1
        saved = torch.load(
            self.checkpoint_dir / "counts.pt", map_location="cpu", weights_only=False
        )
        self.counts.copy_(saved["counts"])
        self.weight_sums.copy_(saved["weight_sums"])
        hidden = torch.load(
            self.checkpoint_dir / "hidden.pt", map_location="cpu", weights_only=False
        ).to(device=self.device, dtype=self.dtype)
        self._save_checkpoints = True
        input_ids = input_ids.to(self.device)
        B, T = input_ids.shape
        print(f"resuming at layer {start_layer}/{self.max_layers}", flush=True)
        with torch.no_grad():
            if start_layer >= self.max_layers:
                out = self.model.model.hyper_connection_mixer(hidden)
                return out
            inputs_embeds = self.model.model.embed_tokens(input_ids)
            position_ids = (
                torch.arange(T, device=self.device)
                .view(1, 1, T)
                .expand(4, B, T)[1:]
            )
            mask_kwargs = {
                "config": self.config,
                "inputs_embeds": inputs_embeds,
                "attention_mask": None,
                "cache": None,
            }
            causal_mask_mapping = {
                "indexed_attention": create_compression_mask(**mask_kwargs),
                "linear_attention": create_recurrent_attention_mask(**mask_kwargs),
            }
            conv_mask = causal_mask_mapping["linear_attention"]
            position_embeddings = self.model.model.rotary_emb(
                inputs_embeds, position_ids
            )
            t0 = time.time()
            for i in range(start_layer, self.max_layers):
                hidden = self.model.model.layers[i](
                    hidden,
                    position_embeddings=position_embeddings,
                    attention_mask=causal_mask_mapping["indexed_attention"],
                    conv_mask=conv_mask,
                    cache=None,
                    ple_input_ids=None,
                )
            hidden = self.model.model.hyper_connection_mixer(hidden)
        print(f"resumed forward done in {time.time() - t0:.1f}s", flush=True)
        return hidden

    def logits(self, input_ids: torch.Tensor, **kwargs) -> torch.Tensor:
        h = self.forward(input_ids, **kwargs)
        with torch.no_grad():
            return self.model.lm_head(h)

    def close(self) -> None:
        for h in self._handles.values():
            try:
                h.__exit__(None, None, None)
            except Exception:
                pass
        self._handles.clear()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--model-path", default=r"D:\cale_weights\qwen4_35b")
    p.add_argument("--max-layers", type=int, default=2)
    p.add_argument("--seq-len", type=int, default=16)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    t0 = time.time()
    s = StreamedQwen4Core(
        args.model_path, device=args.device, max_layers=args.max_layers
    )
    print("loaded non-layers in", round(time.time() - t0, 1), "s", flush=True)
    g = torch.Generator().manual_seed(0)
    ids = torch.randint(1000, 30000, (1, args.seq_len), generator=g)
    h = s.forward(ids)
    print("hidden", tuple(h.shape), h.dtype, float(h.float().abs().mean()))
    print("counts shape", tuple(s.counts.shape), int(s.counts.sum()))
    s.close()
