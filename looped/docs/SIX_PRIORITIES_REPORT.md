# 6개 우선순위 실행 보고 (2026-12-26)

[35B_CORE_EXTRACTION_REPORT.md](35B_CORE_EXTRACTION_REPORT.md)의 "다음 우선순위 6개"를 실제로 실행한 결과.

## 요약

| 우선순위 | 수행한 실험 | 핵심 결과 | 뚜렷한 변화? |
|---|---|---|---|
| **P1** full 35B 60문항 | full 35B PLE-off로 reasoning20 + language20 + commonsense20 streaming | full **70.0%** vs top24 **58.3%**; combined exact McNemar p=.248 | 기준선 완성. top24 열세는 방향성 있지만 유의하지 않음 |
| **P2** REAM | saliency=usage, router-similarity groups, Hungarian neuron alignment merge (activation grouping은 미구현) | triad **25/70/70%** vs naive merge 15/60/65, top24 40/65/70; cal loss 5.294 vs 5.372/4.945 | non-aligned보다 개선됐지만 hard top24 미달. 유의차 없음 |
| **P3** expert-fused LoRA | expert gate_up/down에 rank-8 delta (43.25M), 32k·40step GSM8K CE | loss 4.945→1.503/1.724, triad **30/70/45%** | 아니오. language -25%p 추세, 유의차 없음 |
| **P4** verifier/RL | 200 fresh 산술 MC, 4-sample REINFORCE, EMA baseline, 40step | training reward .40→.10, triad **25/40/35%**, val loss 5.19 | 악화. 학습 붕괴 |
| **P5** 35B layer causal | streaming block skip (0–3, 24–27) on shortest 15 items | (아래에서 갱신) | |
| **P6** capacity | top-64 / top-96 offload | (아래에서 갱신) | |

## P1 — full Qwen4-35B PLE-off 60문항 기준선 완성

이미 reasoning 20 / language 20은 측정돼 있었고, 이번에 commonsense 20을 추가했다(batch 20×271, 40층 streaming, forward 592초).

| 범주 | full 35B PLE-off | top24 | discordant (full-only/top24-only) | paired exact McNemar |
|---|---:|---:|---:|---:|
| reasoning (20) | **50%** | 40% | 5 / 3 | .727 |
| commonsense (20) | **80%** | 65% | 6 / 3 | .508 |
| language (20) | **80%** | 70% | 6 / 4 | .754 |
| **전체 60** | **70.0% (42/60)** | **58.3% (35/60)** | 17 / 10 | **.248** |

- full이 모든 범주에서 accuracy +10~15%p, p(correct)도 더 높다(reasoning .444 vs .301, C .726 vs .656, L .729 vs .696).
- 그러나 n=20/범주로 paired 차이는 유의하지 않다. "top24가 full과 동등"도 "유의한 손실"도 단정할 수 없다.
- full 35B는 PLE-off다. PLE-on 원래 35B 기준선이 없다는 근본 한계는 남는다.

산출: `results/minimal_core/full35b_commonsense20_stream.json`, `full35b_triad60_summary.json`.

## P2 — REAM-style aligned expert merging

이전 non-aligned 병합은 `REAM-inspired usage-weighted merge`: router-similarity group + usage weight 평균으로 triad 15/60/65, cal loss 5.372였다. 이번에는 **Hungarian neuron alignment**를 추가했다.

- 그룹: top-24 usage representative router row와 cosine 최근접으로 256 experts→24 groups (평균 10.7 expert).
- 각 group에서 representative(usage 최고)를 기준으로 **512 SwiGLU neurons의 gate+up projection rows를 normalized cosine cost로 Hungarian matching**; 같은 permutation을 gate·up rows와 down columns에 적용한 뒤, usage count 가중 평균.
- 40층·232 expert/layer = 9,280 pairing 정렬. 40층 build 562초 + state 58초. 결과 모델: `models/ecore4b_qwen4core_top24_reamalign/`.
- **한계: activation-based pseudo-grouping은 미구현.** grouping은 router weight similarity, saliency는 usage count(정확한 REAP output-norm saliency 아님), calibration mix는 기존 GSM8K 256토큰만 사용. 따라서 "formal REAM"의 부분집합.

| 모델 | cal loss | val loss | reasoning/commonsense/language | 생성 |
|---|---:|---:|---|---|
| hard top24 | 4.945 | 4.946 | 40 / 65 / 70 | 파편 |
| REAM-inspired naive merge | 5.372 | 5.339 | 15 / 60 / 65 | `User content...` 반복 |
| **aligned merge (이번)** | **5.294** | **5.253** | **25 / 70 / 70** | 질문 반복 |

- aligned는 naive merge보다 reasoning +10%p, commonsense +10%p, language +5%p, loss -0.078. paired McNemar p=.727/.5/1 — **개선의 방향은 있으나 유의하지 않음**.
- 정렬해도 hard top24에는 못 미친다(25/70/70 vs 40/65/70).

산출: `results/qwen4_core/reamalign_eval.json`, `models/ecore4b_qwen4core_top24_reamalign/merge_meta.json`; 코드 `build_ream_aligned_core.py`.

## P3 — expert-fused weight에 직접 LoRA

- 40개 층의 `Qwen4MoeTextExperts.gate_up_proj[24,1024,2048]`·`down_proj[24,2048,512]`에 expert별 rank-8 A/B delta를 추가.
  - gu_A[24,8,2048], gu_B[24,1024,8], down_A[24,8,512], down_B[24,2048,8].
  - 총 trainable **43,253,760 파라미터**. base weight는 frozen.
- 기존 ordinary LoRA40과 같은 예산: GSM8K train 32,768토큰, seq64, AdamW lr 5e-4, 40 steps.
- teacher-forced: cal 4.945→**1.503**, val 4.946→**1.724**, val token acc 27.1→**63.9%** (ordinary LoRA40: 1.721/1.706/65.5% — 유사).
- 그러나 triad: **reasoning 30% / commonsense 70% / language 45%** (top24 40/65/70). p(correct) .296/.557/.469. 생성 `17 * 19 = 12` (오답), `The sea is a beautiful ocean.` (문법적).
- paired McNemar vs top24: reasoning p=.79, commonsense p=1, language p=.30 — n=20에서 유의하지 않다. 다만 language -25%p의 하락폭은 주목할 만하다.

산출: `results/qwen4_core/top24_expert_lora40.json`, `top24_expert_lora40_eval.json`, `top24_expert_lora40_adapters.pt`; 코드 `expert_lora_top24.py`, `train_expert_lora_top24.py`, `eval_expert_lora_top24.py`.

## P4 — verifier/RL (REINFORCE) 기반 회복

- 200 fresh synthetic 산술 MC 문항(평가 20문항과 exact prompt 중복 제거).
- policy: prompt 끝의 A–D letter logits에 softmax. **verifier reward = 정답 letter 1, 아니면 0** (산술 정답으로 자동 검증). teacher logits 없음.
- REINFORCE: step마다 하나의 prompt에서 4 action sample, EMA baseline, entropy bonus .01. Linear LoRA(602, rank8, 27.65M) lr2e-4, seq112, 40 steps.
- 훈련: 최근 10-step mean reward 0.40(step10)→0.23(step20)→0.20(step30)→0.10(step40); p(correct) .363→.100. **reward가 무너졌다.**
- 최종 평가: cal loss **5.235**, val 5.186; triad **reasoning25 / commonsense40 / language35%** (top24 40/65/70). p(correct) .250/.414/.345. 생성은 비문·파편. paired McNemar vs top24 p=.55/.36/.17로 유의하지 않지만 수치는 전반적으로 악화.
- 해석: 4-sample REINFORCE+EMA baseline이 27.65M adapter에서 불안정. 보상이 sparse(1/4)하고 lr 2e-4가 컸을 가능성. 이 설정에서는 RL이 회복을 못 함.

산출: `results/qwen4_core/top24_rl40.json`, `top24_rl40_eval.json`, `top24_rl40_adapters.pt`; 코드 `train_lora_rl_top24.py`.

## P5 — 35B layer/head causal streaming ablation

full Qwen4-35B PLE-off에서 layer block을 skip한 뒤 같은 프로브를 streaming으로 측정했다. skip hook은 layer forward가 끝난 뒤 그 출력을 입력 hidden으로 대체한다(연산/lifecycle은 유지).

### 짧은 15문항 subset (baseline `full35b_triad_stream.json`과 같은 문항, n=5/범주)

| 조건 | reasoning | commonsense | language |
|---|---:|---:|---:|
| baseline | 20% | 60% | 100% |
| skip block 0 (layers 0–3) | 40% | 80% | 60% |
| skip block 6 (layers 24–27) | 40% | 80% | 80% |

n=5라 각 칸은 1문항 단위다. 두 skip 모두 reasoning/commonsense가 올랐고 language가 내려갔다 — noise와 layer skip의 부작용.

### block0 skip를 reasoning 20문항 전체로 확대

| 조건 | reasoning accuracy | p(correct) |
|---|---:|---:|
| full 35B PLE-off (baseline) | 50% (10/20) | .444 |
| skip block 0 (0–3) | **30% (6/20)** | .273 |

full-only 6 / skip-only 2, exact McNemar **p=.289**. 4B에서 보인 “block 0 제거 → reasoning이 우연 수준”과 같은 강한 붕괴는 **35B에서는 관찰되지 않았다**(30% vs chance 25%, n=20으로 유의하지 않음). early block이 일부 기여한다는 방향은 있다.

- **한계**: full 35B는 head-level ablation을 하지 않았다. layer-level block skip만 수행. n=20 reasoning 전체 외 다른 범주는 n=5 subset만.
- 4B layer 결과(early block 중요, 24층 후보)는 35B에 그대로 일반화되지 않는다.

산출: `results/minimal_core/full35b_skip_0_3.json`, `full35b_skip_24_27.json`, `full35b_reasoning20_skip0.json`; 코드 `full35b_layer_skip_stream.py`, `full35b_reasoning20_skip_stream.py`.

## P6 — top-64/96 capacity boundary

`eval_top48_inmem.py --topk K`로 usage-selected top-64(10.835B, 21.7GB BF16)·top-96(14.87B, 29.7GB) core를 CPU에서 조립하고 accelerate CPU offload로 평가했다. 12문항/범주 subset(같은 top24 문항).

| 모델 | reasoning (n=12) | commonsense (n=12) | language (n=12) | GPU/CPU offload |
|---|---:|---:|---:|---|
| top24 (참조) | **41.7%** | 41.7% | 66.7% | 전부 GPU |
| top48 (이전) | 25.0% | 50.0% | 66.7% | 44 entries |
| top64 | 33.3% | 33.3% | 75.0% | GPU 625 param / offload 340 |
| top96 | 33.3% | **58.3%** | **91.7%** | GPU 433 / offload 532 |

- top64/96 모두 **reasoning은 top24보다 낮거나 같다**. capacity를 늘려도 reasoning 회복 없음.
- top96은 commonsense +16.6%p, language +25%p (4/12→7/12 → 3 discordant; McNemar p=.688/.250)로 수치상 크게 올랐지만 n=12, 통계적으로 유의하지 않다. top48/64/96의 어떤 범주도 top24 대비 유의하지 않았다.
- top64의 p(correct) .324/.485/.782, top96 .335/.557/.947로 language confidence가 증가하는 방향.
- top96은 state 조립 207.5초, dispatch 2.5초, 평가 334초. 하드웨어/commit 한계를 넘는 평가는 가능했지만, **"용량만 키우면 reasoning이 돌아온다"는 가설은 지지되지 않는다.**

산출: `results/qwen4_core/top64_triad_inmem.json`, `top96_triad_inmem.json`.

## 종합: 뚜렷한 변화점

- **긍정적인 뚜렷한 변화 없음.** 6개 우선순위를 모두 시도했지만 hard top-24 core(40/65/70)를 능가하는 설정이 없었다. acc 기준으로 top24가 최고.
- **통계적 판단**: 이번 실험의 triad 차이 대부분은 n=20(또는 subset n=12)에서 paired exact McNemar 유의하지 않음. "개선" 또는 "유의한 악화"라는 주장은 피해야 한다. 다만 훈련 자체의 붕괴(P4 mean reward .40→.10)나 language의 큰 하락폭(P3 70→45)은 별개의 명확한 경고 신호.
- **방향성 있는 관찰**:
  - P2 neuron alignment는 non-aligned merge보다 reasoning +10, commonsense +10, language +5%p (n=20, 유의하지 않음). 그래도 hard top24에는 미달.
  - P5 early block0 skip은 reasoning 50→30% (n=20, p=.289)로 4B의 early-block 중요성 방향은 약하게 지지되지만, 4B처럼 우연 수준으로 붕괴하지는 않음.
  - P6 top96은 commonsense/language가 수치상 상승했으나 reasoning 증가 없음.
- **결론**: 35B reasoning core 후보의 최고는 여전히 **top-24 usage-selected 5.805B core**. 6개 우선순위는 모두 수행됐으나(단 P2 activation grouping·P5 head-level은 미구현) 뚜렷한 성능 향상은 없었다. 이는 "reasoning core가 간단한 extraction/alignment/RL 경로로 깔끔하게 분리되지 않는다"는 이전 결론을 강화한다.
- **진짜 성공으로 가는 다음 방향**은 (1) PLE-on 기준선과 원 모델의 실제 ngram memory 복원, (2) layer/head 수준 세분화와 회로 단위 ablation, (3) task reward RL의 안정화/하이퍼파라미터 탐색(warm-start, lower lr, PPO/GRPO, clipped update), (4) 정식 REAM의 activation grouping까지 포함한 재구현이다. 단, 이번 6개 우선순위 안에서는 "뚜렷한 긍정 변화"를 발견하지 못했다.
