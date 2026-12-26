# E-CoRe-4B v0.1 — model card (working prototype)

## What it is

E-CoRe-4B is a **4B+ reasoning runtime** built on the public **Qwen/Qwen3.5-4B** backbone (Apache-2.0, downloaded to `models/Qwen3.5-4B`).

- Backbone parameters: **4.66B total** (4.0B language; BF16 safetensors metadata 4,659,865,088 parameters, including the vision side).
- Backbone architecture: 32 layers, hidden 2560, 4 KV heads, hybrid linear attention (Gated DeltaNet) + gated full attention. The token-recurrent path is built into the base model.
- Backbone weights: **not modified**.
- Inference layer: `src/ecore4b/runtime.py` implements adaptive multi-candidate numeric reasoning:
  1. K sampled reasoning attempts (temperature/top-p/top-k).
  2. A **format-level verification gate** — only candidates ending in a parseable numeric answer (`Final answer: <number>`) are eligible.
  3. **Adaptive stopping** — stop when two candidates agree on the same verified numeric answer; otherwise continue up to K.
  4. Majority/plurality selection among verified candidates.

This E-CoRe layer uses the parts of the blueprint supported by our micro-pilots: token recurrence (already inside Qwen3.5-4B), multi-hypothesis search, verification gating, and compute-aware stopping. It does **not** include learned energy search, the three-level CMS, or self-improvement. No distillation and no teacher-output training are used anywhere.

## Files

- Base weights: `models/Qwen3.5-4B/` (~8.7 GiB BF16; downloaded from Hugging Face, not trained here).
- Runtime: `src/ecore4b/runtime.py`
- CLI: `src/ecore4b/cli.py`
- GSM8K pilot evaluator: `research/ecore4b/eval_gsm8k.py`
- Pilot outputs: `results/ecore4b/`
- Broader plan / honest limits: `docs/RESEARCH_REPORT.md`, `docs/CORE_EXTRACTION_BRAINSTORM.md`

## Quick use

```powershell
cd C:\looped
.venv-rocm\Scripts\python.exe -m ecore4b.cli `
  "What is 17*19? Respond with only one line: Final answer: <number>." `
  --mode greedy --max-new-tokens 64 --no-thinking

.venv-rocm\Scripts\python.exe -m ecore4b.cli `
  "A train travels 60 km/h for 2.5 hours. How far does it travel?" `
  --mode ecore --k 3 --max-new-tokens 200 --no-thinking --brief
```

The runtime uses the tokenizer's `<|im_end|>` end-of-turn id, `EOS` and bf16 weights. `sdpa` attention was verified on the RX 9070 for Qwen3.5-4B; `eager` is available as a conservative fallback. ROCm PyTorch 2.9.1 prints reference-kernel fallbacks for Gated DeltaNet; generation is correspondingly slower than a tuned serving engine.

## Observed behaviour (pilot, not a benchmark)

Measured on the local RX 9070 (16GB), BF16, sdpa:

- Model load: ~6–9s; GPU allocated after load ~9.18GB.
- Prompted with a brief no-thinking format (`--no-thinking --brief`), each of five GSM8K test questions (indices 30–34) was answered correctly. Q30 required 140 new tokens/15.6s; Q31–Q34 averaged ~8s each after load. Q30 under a longer, less constrained thinking prompt was truncated at 256 tokens and got the wrong answer (a **budget/format sensitivity**, not a benchmark result).
- These GSM8K test items may have appeared in the backbone's pretraining data. They are a **sanity check only**, not evidence of generalisation or frontier reasoning.
- E-CoRe adaptive candidate selection was run on a short train-distance question ("A train travels at 60 km/h for 2.5 hours. How far does it travel?"). Greedy answered `Final answer: 150` with 8 new tokens (~5.7s generation). E-CoRe adaptive mode generated 2 candidates, both `150`, stopped with `stop_reason="agreement"` after 47 total new tokens (~15.3s generation; 21.9s wall including model load). Outputs are saved in `results/ecore4b/demo_greedy_train.txt` and `demo_ecore_train.txt`.
- **Adaptive stopping is not a verifier.** If the first two sampled candidates agree on a wrong number, E-CoRe stops and returns it. Agreement-based stopping is a compute heuristic, not evidence of correctness.

## Honest limitations

- We did **not** pretrain or fine-tune a 4B model. The 4B+ reasoning capability comes from the open Qwen3.5-4B weights; our contribution is the E-CoRe inference layer and evaluation.
- 4.66B is 4B+ by total parameter count; the language backbone is 4.0B. 
- The verification gate checks answer **form**, not truth. An agreeing pair of wrong answers will stop early and be selected. This is the exact failure mode found in our memory-gate pilot: the gate is only as good as the verifier.
- The runtime is numeric-answer specific; not yet a general open-ended reasoning agent.
- No claim of beating frontier systems or of reproducing the E-CoRe paper-level claims. Those remain future work.

## License / provenance

Qwen3.5-4B is Apache-2.0; its license and model card are kept in `models/Qwen3.5-4B/`. E-CoRe-4B is an independent research wrapper and is not an official Qwen release.
