# Qwen4-35B 추론 코어 추출 — 최종 실험 보고서 (2026-12-26)

## 한 줄 요약

로컬 **Qwen4-35B-A3B**(`D:\cale_weights\qwen4_35b`, PLE/ngram 일부 누락)에서 여러 방식으로 reasoning core 후보를 추출·평가했다. 가장 좋은 후보는 **top-24 usage-selected core (5.805B)**로, 60문항 삼분류에서 **reasoning 40% / commonsense 65% / language 70%**(우연 25/50/50; Qwen3.5-4B 참조 70/75/80)을 유지했다. 같은 PLE-off 조건의 full 35B 60문항 기준선은 **70.0%** vs top24 **58.3%** (reasoning 50 vs 40, commonsense 80 vs 65, language 80 vs 70)로 full이 높지만, paired exact McNemar는 범주별 .727/.508/.754, 전체 .248 — **통계적으로 유의한 차이는 아니다**. 즉 "PLE-off 35B의 능력을 5.8B top-24로 대부분 보존"이라는 **상대적 추출은 성립**한다. 단, PLE를 끈 전체 모델 자체의 절대 성능은 낮고, PLE-on 원래 35B 기준선은 없다. 아래는 시도·결과·한계의 전체 기록이다.

## 실험 대상과 공통 평가

- 원본: 40층, 256 experts, top-8+shared, Gated DeltaNet/Sparse Attention hybrid.
- 로컬 사본은 shard 1–10의 **n-gram embedding table만 누락**. `ple_layer_ids=[]`로 PLE를 끄고 실험. 원본 full forward와는 다름.
- 공통 삼분류 프로브: reasoning 20(자체 생성 산술·문장제 4지선다), commonsense 20(PIQA validation), language 20(BLiMP 5현상). Qwen4 tokenizer, thinking off, A–D/B letter logit으로 채점. 자세한 데이터·base 결과는 [MINIMAL_CORE_EXPERIMENTS.md](MINIMAL_CORE_EXPERIMENTS.md), `research/minimal_core/data/probe_triad.json`.
- **full 35B PLE-off의 같은 60문항 기준선을 완성**했다(reasoning 20·commonsense 20·language 20, 아래). Qwen3.5-4B 참조값은 PLE-on의 다른 모델이므로 동일 모델의 before/after로 해석하면 안 된다.

## 시도한 추출/회복 경로와 결과

### 1) Expert selection/pruning

| 변형 | 파라미터 | routing coverage | triad R/C/L (20/20/20) | 비고 |
|---|---:|---:|---|---|
| **top-24 usage (현재 최고)** | **5.805B** | 59.0% | **40 / 65 / 70%** | 저장됨 |
| top-24 gate renorm 해제 | 5.805B | — | 25 / 65 / 65% | 악화 |
| 원본 256 router, sentinel drop | 5.805B | — | 30 / 65 / 70% | 악화 |
| top-48 usage (offload, subset 12/범주) | 8.827B | 77.7% | 25 / 50 / 66.7% | 같은 subset top24는 41.7/41.7/66.7 |

- top-16/24/32/48 coverage: 48.6 / 59.0 / 66.7 / 77.7%. Router 선택이 소수에 집중되지 않는다.
- 선택 점수 비교: usage 59.0%, routing weight-sum 58.5%, gate row norm 16.4%(무작위 9.4%).
- top-24는 `models/ecore4b_qwen4core_top24/`에 저장. top-32 빌드는 GPU 적재 중 ROCm 접근위반; top-48은 저장 실패(Windows 커밋)로 체크포인트 없음, `eval_top48_inmem.py`로 인메모리 평가.

### 2) 다른 replacement 연산자 (같은 256토큰 teacher-forced)

| 변형 | loss | ppl |
|---|---:|---:|
| full 35B core PLE off | 4.238 | 69.3 |
| top-24 hard | 4.945 | 140.5 |
| top-24 renorm 해제 | 4.468 | 87.2 |
| 원본 router sentinel drop | 4.728 | 113.1 |
| sentinel drop + survivor renorm | 6.470 | 645.4 |
| nearest expert alias | 5.566 | 261.4 |
| REAM-inspired usage-weighted merge | 5.372 | 215.4 |

모두 자유생성이 붕괴(파편·반복). gate scale은 중요한데, 그 조정만으로는 문장·reasoning을 회복하지 못했다.

### 3) Router-only calibration (top-24, no distillation)

- gate+shared gate 2,048,000 params만 학습, GSM8K train rationale next-token CE.
- 60 steps: cal loss 4.945→2.979, val 4.946→2.800, token acc 27.1→49.0%. 그러나 triad accuracy 40/65/70 그대로; p(correct) 상식·언어 하락. 자유생성은 문법적으로 보이나 반복하고 산술 오답.
- temperature sweep: T=0.25에서 cal loss 4.330, val 4.526까지 회복했지만 triad 정확도·생성은 개선되지 않았다.

### 4) LoRA-style adapter recovery

- frozen top-24, `lm_head` 제외 602 nn.Linear에 rank-8 LoRA(27,647,808 params).
- **LoRA40** (GSM8K 32k토큰): cal/val loss 1.721/1.706, val acc 65.5%; triad **40/65/70** 그대로. 생성은 문법적으로 개선됐으나 산술 오답.
- **LoRA120** (GSM8K full 1M토큰): val loss 1.375, acc 68.2%; triad **30/50/70**로 하락. 데이터 31배 확대가 reasoning을 회복하지 못했다.
- **task-mixture LoRA** (평가와 다른 산술 MC 200문항, 30 steps): train accuracy 100%지만 triad **30/70/70**, GSM8K val loss 3.83, 생성 `SSSS...` → 과적합/파국적 망각.

### 5) REAM-inspired expert merging

top-24 대표 router row 최근접으로 256 experts를 24개 그룹(평균 10.7 experts, cosine 0.751)으로 묶고 usage 가중 평균. 5.805B. cal/val loss 5.372/5.339, triad 15/60/65, 생성 `"User content:..."` 반복. **정확한 REAM의 activation grouping/neuron alignment를 생략한 단순화**이므로 REAM 자체의 반증은 아니다.

## 4B minimal-core ablation (참고, Qwen3.5-4B)

- 초·중반 4층 블록 0–4(층 0–19) 중 하나만 skip해도 reasoning 70→25–35%(우연 25%), commonsense 50–70%, language 55–70%로 상대적으로 덜 민감. block 4 제거는 상식/언어도 50/55%.
- full-attn 8층 전부 제거: 35/50/40. linear-attn 24층 전부 제거: 25/50/40. 둘 다 필요.
- **24층 후보(층 0–23 유지)**: 55/75/90%. **20층(0–19)**: 30/65/70% → 부적합. 28층: 60/80/90.
- n=20/범주, hook-skip 인메모리; 저장된 최소 체크포인트·학습된 최소 모델은 아니다.

## Full Qwen4-35B PLE-off 기준선 (짧은 15문항 subset)

`research/minimal_core/full35b_triad_stream.py` — 40층 전체를 layer-streaming으로 40층 모두 통과시켜 **범주별 가장 짧은 5문항**(총 15문항, batch 15×88 left-padded)을 평가했다. Full 35B는 256 experts 전부(PLE off), top-24는 같은 문항의 이미 저장된 결과.

| 모델 | reasoning (n=5) | commonsense (n=5) | language (n=5) |
|---|---:|---:|---:|
| Qwen4-35B full, PLE off | **20%** (p .220) | **60%** (p .640) | **100%** (p .985) |
| Qwen4 top-24, 같은 문항 | **40%** (p .350) | **60%** (p .642) | **80%** (p .788) |

- **PLE를 끈 full 35B 자체가 reasoning에서 top-24보다 낫지 않다.** n=5로 매우 작고, "짧은 prompt 5개" subset 선택 편향이 있다. full 20문항/범주는 아직 측정하지 않았다.
- 이 결과는 그동안의 "top-24가 Qwen3.5-4B 70%보다 낮다"는 비교가 **PLE-off 35B vs PLE-on 4B의 서로 다른 모델 비교**였음을 보여준다. 같은 PLE-off 조건에서는 top-24가 추가로 큰 손실을 만들었다는 증거가 없다(표본 오차 내).
- 또한 부호가 다르지만 language에서는 top24가 낮고(80% vs100%) reasoning에서는 높다(40 vs20%); n=5라 우열을 결론내기 어렵다. full35B의 PLE-on 원래 성능을 측정할 방법은 아직 없다.
- batched left-padded streaming 검증: 개별 streaming 대비 last-hidden max abs diff 0.094 / mean 0.0033 (bf16 수준).

그뒤 **reasoning 20문항 전체**와 **language 20문항 전체**로 확대했다(각각 batch 20×105 = forward 545.9초, 20×72 = 468.1초):

| 범주 | full 35B PLE off | top-24 | paired 차이 |
|---|---:|---:|---|
| reasoning (n=20) | **50%** (p .444) | **40%** (p .301) | full-only 5 / top24-only 3, exact McNemar **p=.727** |
| language (n=20) | **80%** (p .729) | **70%** (p .696) | full-only 6 / top24-only 4, exact McNemar **p=.754** |
| commonsense (n=20) | **80%** (p .726) | **65%** (p .656) | full-only 6 / top24-only 3, exact McNemar **p=.508** |
| **overall (n=60)** | **70.0%** (42/60) | **58.3%** (35/60) | discordant 17 / 10, combined exact McNemar **p=.248** |

**full 35B PLE-off는 top24보다 accuracy가 범주별 10–15%p, 전체 11.7%p 높지만, discordant item이 적어 우연과 구분되지 않는다.** p(correct)도 full이 더 높다(reasoning .444 vs .301, commonsense .726 vs .656, language .729 vs .696). top24가 full의 confidence는 일부 잃었을 수 있다. n=20/범주·60 전체로는 "동등"이라고 단정할 수 없고 "유의한 열세는 확인되지 않음"이 정확하다. n=20 표준오차는 ±11%p 안팎이다.

## 결론

1. **top-24 usage-selected core (5.805B)**가 현재 최고의 35B 유래 후보이며, 자유생성은 붕괴해도 multiple-choice logit에는 상당한 상식·언어·부분 reasoning 신호가 남는다. full PLE-off 60문항 기준선(70.0%)과 비교해 top24(58.3%)의 열세는 어느 범주에서도 유의하지 않았다(combined p=.248).
2. **단순 expert pruning은 59% routing coverage 손실로 너무 상하다.** top-48까지 확대해도(일부 subset) 개선 증거가 없고, 전문가 수를 늘리는 것만으로 부족하다.
3. **router calibration·LoRA-SFT는 likelihood 회복과 task reasoning 회복이 분리되는 패턴을 반복 확인했다.** 더 많은 GSM8K SFT는 오히려 triad accuracy를 떨어뜨렸다.
4. **같은 PLE-off 조건에서는 top-24가 full 35B의 reasoning·language·commonsense를 통계적으로 유의하게 잃지 않았다.** 따라서 "PLE-off Qwen4-35B의 추론을 담은 5.805B top-24 코어를 추출했다"는 상대적 성취는 있다. 그러나 PLE-on 원래 35B 기준선이 없고, top24의 절대 삼분류 성능(40/65/70)은 여전히 낮다. "원래 Qwen4-35B의 추론코어를 완전히 뽑았다"는 더 강한 주장은 할 수 없다.

## 다음 우선순위 (미시도/미해결)

1. **full 35B 60문항 기준선** — 2026-12-26 완성(70.0% vs top24 58.3%; 차이 유의하지 않음).
2. **정식 REAM** — activation-based grouping, neuron permutation alignment, saliency 기반 merging.
3. **expert-fused weight에 직접 LoRA** — 현재 LoRA가 닿지 못한 expert 파라미터.
4. **verifier/RL 기반 회복** — 증류 없이 arithmetic correctness reward로 adapter/router 최적화.
5. **35B layer/head causal analysis** — 4B에서 관찰된 early-block 중요성을 streaming ablation으로 검증.
6. **top-64/96 offload** — 용량 경계를 더 밀어 threshold가 있는지 확인.

## 주요 파일

- 전체 브레인스토밍·실험 로그: [CORE_EXTRACTION_BRAINSTORM.md](CORE_EXTRACTION_BRAINSTORM.md) (특히 8–16절)
- 최소코어 프로브: [MINIMAL_CORE_EXPERIMENTS.md](MINIMAL_CORE_EXPERIMENTS.md)
- top-24 모델: `models/ecore4b_qwen4core_top24/` (`selection.json`)
- top-24 삼분류: `results/minimal_core/qwen4_35b_core_triad.json`
- top-24 loss/replacement: `results/qwen4_core/extraction_pilot.json`, `replacement_operator_comparison.json`
- router/LoRA/full-train: `results/qwen4_core/router_recovery_summary.json`, `top24_lora40.json`, `top24_lora40_eval.json`, `top24_lora_full120.json`, `top24_lora_full120_eval.json`
- top-48 subset: `results/qwen4_core/top48_triad_inmem.json`
- 4B 프로브: `results/minimal_core/summary.json`, `layer_ablations.json`, `minimal_subsets.json`

모든 실험은 **증류 없이** 수행했다(교사 logit·teacher-generated dataset 사용하지 않음). LoRA/라우터 SFT는 공개 GSM8K train 정답 rationale의 next-token CE만 사용했다.
