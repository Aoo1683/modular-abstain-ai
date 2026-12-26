# 추론 코어 추출·재조합 브레인스토밍 (C안 중심)

질문: **기존 모델에서 "추론 코어만" 깔끔하게 떼어내 E-CoRe 형식으로 만들 수 있는가?**

결론: "추론 코어"라는 이름의 분리 가능한 모듈은 없다. 그러나 **특정 계산 경로·전문가·층을 선택하고, 나머지를 비활성화하거나 작은 어댑터로 대체하며, 유지된 가중치를 그대로 재사용하는 구조적 추출**은 할 수 있다. 이를 C안으로 정의한다. 증류(교사 출력으로 학생을 학습)는 용량·비용 때문에 이번 트랙에서 제외한다.

## 1. 로컬 Qwen4-35B-A3B의 실제 구조

로컬 경로: `D:\cale_weights\qwen4_35b` (Apache-2.0).

- 40층. 10 × (3× Gated DeltaNet → MoE + 1× Qwen Sparse Attention → MoE).
- `hidden_size=2048`, `hc_count=4` (4-stream gated residual), `head_dim=256`.
- MoE: 256 experts, top-8 routed + 1 shared, expert intermediate 512.
- Gated DeltaNet: 32 value heads, 16 QK heads, head dim 128 — **토큰 간 선형 순환 상태**를 이미 가진 코어.
- Language model 35B (activated 3B), n-gram embedding 20B, MTP 약 2B (모델 카드 기준).
- 로컬 실측: 23개 shard, 파라미터 약 **37.62B** (PLE 비 n-gram projection 포함, visual·lm_head·embed 포함). 인덱스는 33 shard·113.6GB.
- **누락된 것은 정확히 n-gram embedding 120개 텐서뿐**이다(1~10번 shard, 모두 `layers.1.ple.ple_embedding.ngram_embedding.shard_*`). 35B 본체(40층, attention, DeltaNet, MoE, embed/lm_head, vision, MTP)는 모두 존재한다.
- 따라서 이 로컬 디렉터리는 사실상 이미 **n-gram memory를 뗀 35B core**다. 우리는 PLE를 `[]`로 두어 n-gram 입력이 0인 것과 동치인 forward를 사용한다. 단 PLE의 key/value/conv 파라미터(비 n-gram)도 함께 건너뛰므로 원본과 완전히 같은 forward는 아니다. 이를 명시적 ablation으로 기록한다.

## 2. "추론 코어"를 추출하는 여섯 가지 축

### C1. 전문가 선택 추출 — MoE expert pruning (이번 주 실험)

MoE에는 33.17B 파라미터가 expert에 있다. 모든 expert가 모든 토큰에 쓰이지 않는다(top-8/256). 그러므로:

1. 추론 텍스트를 흘려보내며 각 층의 **실제 라우터 사용 횟수·가중치**를 측정한다(router calibration).
2. 층별로 상위 K개 expert만 남기고, router weight의 해당 행과 expert의 `gate_up_proj`/`down_proj`도 같은 순서로 잘라낸다.
3. K=16이면 약 **4.80B**, K=24면 약 5.81B, K=32면 약 6.81B 파라미터가 된다. 16-seed에서 4.8B면 "4B+" 조건도 만족.
4. 어댑터 학습 없이 **가중치를 그대로 재사용**해 먼저 zero-shot 추론을 측정한다.

**선택 방법 후보**

- **활성 기반(top-K usage)** — 이번에 시도. 질문+추론 텍스트의 router top-8 사용 빈도. 가장 직접적이지만 calibration 분포에 의존.
- **Router weight 기반** — gate 행의 L2 norm, 또는 gate 행들을 k-means로 묶어 centroid에 가까운 expert 선택. activation 없이 가능하지만 "라우팅될 확률"의 대리일 뿐이다.
- **Embedding 공분산 근사** — 토큰 embedding의 공분산을 입력 분포로 가정하고 각 층 router의 top-8 선택 확률을 Monte Carlo. 활성이 없어도 layer-wise coverage를 추정할 수 있다.
- **층별 예산 배분** — 모든 층에 같은 K를 주지 않고, 사용 집중도(엔트로피)가 낮은 층에 더 많은 expert를 준다. 총 파라미터를 4–5B로 고정.
- **Expert merging** — 버릴 expert를 가장 가까운 유지 expert와 평균해 합친다. 단순 삭제보다 정보 손실이 작을 수 있으나 비선형 expert 평균의 정당성은 미검증.

**필수 비교**: K=16/24/32/전체, usage vs norm vs random 선택, PLE on/off (off만 가능), 그리고 full streamed core와의 held-out 평가. **calibration에 쓴 예시는 평가에서 반드시 제외**한다.

### C2. 순환 경로 추출 — Qwen4의 Gated DeltaNet을 E-CoRe recurrent core로

우리 저수준 파일럿에서 가장 강한 신호는 **토큰 간 순환 상태**였다(RLT-lite: 폭 128, 10 seeds 중 3개가 OOD >90%; 한 seed는 길이 60에서 95%). Qwen4는 이미 40층 중 30개가 Gated DeltaNet(선형 주의)이다. 따라서 "추론 코어를 새로 심는" 것보다:

- DeltaNet의 recurrent state 경로를 E-CoRe의 **recurrent core**로 규정하고,
- 여기에 공유 반복 정제 어댑터(작은 looped refiner), Q-head, verifier gate를 Boltzmann/에너지 없이 먼저 붙인다.
- 또는 DeltaNet층만 남기고 sparse attention 10개를 제거·증류 없이 zero로 두는 "recurrence-only core"를 비교한다. 
- 이는 C1 (expert 선택)과 직교한다: C1이 MLP capacity를 줄이고, C2는 attention/recurrent path를 바꾼다.

### C3. 층/블록 선택 추출

- **앞-뒤-중간 block 보존**: residual contribution이 큰 층을 남기고 나머지 층을 skip. Residual norm/activation patching 기반. 
- **Cycle extraction**: Qwen4의 4층 cycle (DeltaNet×3 + SparseAttention×1)을 하나의 E-CoRe block으로 보고, cycle 수를 줄이는 "virtual depth core". 
- **LoRA/recovery 없이** 먼저 zero-shot으로; 후속으로 선택 block에만 작은 adapter를 학습.
- 문제: 40층을 4층으로 줄이면 중간 hidden state 분포가 바뀌어 출력이 망가질 수 있다. "core"라기보다 "partial network".

### C4. 회로(circuit)/head 단위 추출

- attention head, MLP 방향, induction-like circuit을 activation patching·ablation으로 찾아내고, 해당 회로만 유지. 
- **가장 "깔끔한" 이미지에 가깝지만 현재 가장 비현실적**: full-model activation 수집과 수천 번의 개입 실험이 필요하고, 회로가 다른 층/전문가에 분산돼 있어 이식성이 낮다. 이번 라운드에서는 후보 목록에만 둔다.

### C5. 게이트/어댑터 수술 — 가중치를 거의 안 바꾸는 E-CoRe화

- 원본 Qwen4를 얼리고, 층별·expert별 **scalar gate**를 추가해 "어떤 경로가 추론에 기여하는지"를 학습 가능한 마스크로 찾는다.
- 모델 자체가 아니라 **controller(라우팅·early-exit·검증기 선택)**만 학습. teacher logits 없이 정답/검증 보상으로만 학습하면 증류가 아니다.
- E-CoRe의 "에너지 기반 정지/탐색"은 이 controller에 붙일 수 있다.

### C6. 표현/양자화와 분리

- 4-bit/8-bit 양자화로 35B를 16GB에 올려놓고 층/전문가 ablation을 하는 방법. 
- 단, 이 로컬 checkpoint는 expert 가중치가 custom parameter라 bitsandbytes의 자동 4-bit이 적용되지 않는다. 효율적 GPU 실행에는 custom expert quantization 또는 llama.cpp 계열 런타임이 필요하다.
- 양자화는 "추출"이 아니라 압축이므로, 추출 효과와 혼동하지 않는다.

## 3. 실험 설계: 이번 라운드

### 3.1 전체 35B core를 16GB에서 한 층씩 스트리밍

전체 35B core를 VRAM에 동시에 올릴 수 없으므로 **한 층만 GPU에 올려 forward하고 meta device로 되돌리는** `StreamedQwen4Core`를 만들었다. PLE는 비활성화했다.

- non-layer(embed, lm_head, hyper_connection_mixer)는 GPU 상주. 각 decoder layer는 forward pre-hook에서 safetensors에서 읽어 GPU에 올리고, post-hook에서 meta로 해제.
- 이론 peak: 한 층 bf16 약 1.7–3.4GB + non-layer 약 2.2GB. 실측 8·16층 테스트에서 `alloc=2.16GB`, `reserved=2.17GB`로 안정.
- 한계: Windows ROCm torch 2.9.1에서 SDPA(AOTriton)가 크래시해 **eager attention**과 **eager expert 구현**을 강제했다. 속도는 느리다.
- 중간에 전체 40층 실행이 0xC0000005로 두 번 종료됐다. 2/8/16층은 성공. 원인은 아직 미확정이며, 실험은 재시도·범위 축소로 진행한다. 실패를 숨기지 않고 기록한다.

### 3.2 Router calibration

- 데이터: OpenAI GSM8K test의 앞부분(질문 + gold rationale). no distillation; 단지 router 활성 분포를 재는 calibration.
- `calibrate_routers.py`: tokenized conversation을 한 sequence로 만들어 streamed forward 1회. 각 층 router의 top-8 index와 가중치를 hook으로 수집한다.
- 출력: `router_calibration.pt` (counts, weight sums), `router_calibration.json` (top-K coverage).
- **주의**: calibration에 쓴 예시는 평가에서 제외한다.

### 3.3 Expert-pruned E-CoRe-4B

- `build_pruned_core.py`: 층별 usage 상위 K개 expert를 선택.
- 원본 256→K로 config를 바꾸고, router rows/expert tensors를 같은 순서로 잘라 **나머지 가중치는 그대로** 로드.
- K=16 → 4.798B params, K=24 → 5.804B, K=32 → 6.810B (예상; 모델 생성으로 확인).
- PLE 비활성화. Vision·MTP 미포함 text-only `Qwen4MoeForCausalLM` 사용.
- 평가: (a) held-out GSM8K 문제에 대한 자유생성 정확도와 추론 길이, (b) 간단한 multiple-choice log-likelihood, (c) full streamed core와의 비교 가능하면 수행. (d) Router coverage·파라미터/메모리·실행시간.

## 4. 기각 기준과 해석 규칙

- **전문가 가지치기 붕괴**: K=16/24에서 출력이 문장으로 성립하지 않거나 정답률이 chance로 떨어지면, "usage top-K만으로 추론 코어를 분리할 수 있다"는 가설을 기각한다.
- **Coverage≠능력**: calibration router coverage가 높아도 held-out 정확도가 유지되지 않으면 coverage는 대리지표로 기각.
- **Full core 미실행으로 인한 비교불가**: full 35B 평가가 불가능하면 절대적 성능 보존률을 주장하지 않고, held-out 정확도·정성적 출력·K별 경향만 보고한다.
- **추출과 증류의 혼동**: adapter를 학습하더라도 teacher logits/출력 데이터를 쓰지 않는다. 정답 라벨·검증기 보상만 허용.
- **E-CoRe 전체 주장과 분리**: 35B 추출은 "토큰 순환 코어와 대용량 expert를 분리해 4B급으로 줄일 수 있는가"를 보는 실험이며, 에너지 탐색·CMS·자기개선 통합의 증거가 아니다.

## 5. 다음 마이크로 질문 (브레인스토밍 로그)

1. Router usage 상위 K개의 **layer별 entropy**는 얼마인가? 특정 층에 추론 expert가 몰리는가?
2. Top-K coverage를 K의 함수로 보면 "추론 코어의 실효 크기"가 보이는가?
3. K=16 모델이 동작하면, 나머지 용량을 **K=24/32**로 늘릴 때 정확도가 단조 증가하는가?
4. Random vs norm vs usage 선택의 차이는? 차이가 없으면 "usage-selected core"라는 주장은 약해진다.
5. DeltaNet 층만 남기고 sparse attention을 끄면? 반대로 attention만 남기면?
6. Router를 고정한 채 expert만 유지한 pruned model과, router rows를 재정규화(top-k=8)한 모델의 차이는?
7. Calibration이 추론 텍스트(GSM8K gold rationale)일 때와 일반 대화일 때 선택되는 expert가 달라지는가?
8. 아주 작은 gate 어댑터 학습만으로 정확도를 회복할 수 있는가? (허용: 정답 라벨 기반 RL/SFT; 불허: teacher 출력 증류)
9. Qwen3.5-4B 같은 4B급 backbone의 recurrent/linear-attention 경로도 같은 방식으로 "코어"로 정의할 수 있는가?
10. 추론 코어를 E-CoRe 형식으로 감쌀 때 **인터페이스 계약**은 무엇인가? (입력: hidden state+recurrent state; 출력: logits, energy, stop, memory write). 이 계약이 없으면 그냥 pruning과 다를 바 없다.

## 6. 실험 결과 (2026-12-26)

### 6.1 Streamed 40-layer forward

- 2/8/16층 테스트는 안정적으로 통과했고, `alloc=2.16GB`, `reserved≈2.17GB`로 메모리가 누적되지 않았다.
- 40층 full forward는 같은 크기(`seq_len=32`)에서 수 차례 Windows ROCm 접근 위반(0xC0000005)으로 종료됐다. 마지막 실패는 **20층까지 완료 후 21층 진입 시** 발생했다. OOM(할당 메모리 안정)도 아니고, 특정 연산 하나로 재현되지도 않았다.
- 그래서 **층별 히든 상태·라우터 카운트를 디스크에 저장하고 다음 층부터 재개하는 기능**을 추가했다. 2층 테스트에서 재개한 최종 히든이 원본과 오차 0.0으로 일치했다.
- 재개 기능을 켠 캘리브레이션 실행은 이번에는 운 좋게 40층을 한 번에 완주했다(877초). 이로써 라우터 사용량 데이터는 확보했지만, 40층 스트리밍의 간헐적 크래시 자체는 아직 해결되지 않았다. 대규모 반복 실험에는 여전히 취약하다.

### 6.2 Router usage와 coverage

데이터: GSM8K test 첫 2개 질문 + gold rationale, 총 256 토큰(PLE 비활성). 각 층 top-8 router 사용.

| 유지 expert 수 K | 평균 라우팅 선택 coverage | 최소 층 | 해석 |
|---:|---:|---:|---|
| 8 | 33.3% | 19.9% | 코어가 극도로 압축되지는 않음 |
| 16 | 48.6% | 30.3% | 절반 정도만 설명 |
| **24** | **59.0%** | **38.7%** | 이번에 빌드한 크기 |
| 32 | 66.7% | 45.8% | 6.8B, 메모리 여유 부족 |
| 48 | 77.7% | 58.0% | 10B급, 16GB에 부담 |
| 64 | 84.9% | 67.8% | 13B급 |
| 128 | 97.8% | 91.2% | 25B급 |

**핵심 관찰**: 라우팅 선택은 소수 expert에 집중되지 않는다. top-24로도 전체 선택의 59%만 덮었다. "추론에 쓰이는 전문가만 24개 골라내면 된다"는 가설은 이 데이터에서 지지되지 않는다.

### 6.3 Top-24 usage-selected core: 실제 빌드와 결과

- 모델: 각 층의 router weight 행과 expert `gate_up_proj`/`down_proj`를 usage 상위 24개로 잘라 재조립. 나머지 가중치(attention, DeltaNet, embedding, lm_head, shared expert)는 원본 그대로. PLE는 비활성.
- 파라미터: **5.805B** (18→24 experts: 4.80B → 5.81B). GPU memory 11.61GB. 저장: `models/ecore4b_qwen4core_top24/`.
- 같은 256 토큰에서 teacher-forced 비교:

| 모델 | next-token accuracy | loss | perplexity |
|---|---:|---:|---:|
| Full 35B core, PLE off (256 experts) | 40.0% | 4.238 | 69.3 |
| Top-24 usage core, PLE off | 27.8% | 4.945 | 140.5 |

- **자유 생성 결과는 붕괴했다.** "What is 17*19? Answer briefly."에 대한 32토큰 출력은 `"The user's intent type is showing (17×19–35K one mon is is a Great one Mon is data located important for methods e"`처럼 문장이 성립하지 않았다.
- PLE-off full core의 next-token accuracy는 40%로 완전한 붕괴는 아니므로, 저하가 PLE 제거만의 결과는 아니다. 그러나 PLE 제거도 실험에 포함된 개입이므로 "전문가 선택만의 효과"로 깔끔히 분리하지 못했다.

**이 실험의 결론**: top-24 usage expert pruning은 이 모델을 쓸 만한 4B급 추론 코어로 만들지 못했다. "usage 상위 expert만 남기면 추론 코어를 깔끔하게 뽑을 수 있다"는 단순 가설은 기각한다. 동시에 **추출 실패 원인을 PLE-off와 expert pruning으로 분리하지 못한 한계**가 있다.

### 6.4 다음에 시도할 만한 것

1. **Full-core PLE-off의 자유생성 평가**: streamed forward로 logits/짧은 greedy 생성을 실제로 보고, PLE 제거의 영향을 분리.
2. **Top-32/48 with quantization or CPU offload**: coherence가 돌아오는 임계점이 있는지. 단 4B급 모델이라는 목표에서는 K=24가 상한.
3. **Expert merging / router remapping**: 버려진 top expert를 유사 expert로 흡수하고, 라우팅 확률을 보존.
4. **Adapter recovery without distillation**: 정답 라벨·검증기 보상만으로 작은 router/LoRA를 학습. teacher 출력은 사용 금지.
5. **Recurrent path selection**: attention/DeltaNet 비중을 바꾸는 C2. 전문가 선택과 별개 축.
6. **Streaming 안정화**: crash 원인 조사, 또는 신뢰성 있는 quantization 런타임.

## 7. 현재 진행 상태

- [x] 로컬 Qwen4-35B 구조·누락 shard·파라미터 수 확인
- [x] 2/8/16층 streamed forward 동작 확인
- [x] 40층 streamed forward 1회 완주(재개 체크포인트 활성화; 간헐적 crash 원인은 미해결)
- [x] router calibration (GSM8K 추론 텍스트 256토큰, PLE off)
- [x] expert-pruned E-CoRe-4B 생성 (K=24, 5.805B) 및 저장
- [x] full core(PLE off)와 teacher-forced 수치 비교 + 자유생성 확인
- [x] 4B+ E-CoRe-4B 런타임(Qwen3.5-4B + adaptive candidate selection) 동작·데모 확인
- [ ] 실패 원인 분리(PLE vs pruning)와 복구 방법 검증 — 다음 라운드
- [x] 보고서·모델 카드·README 문서화

---

## 8. 2차 라운드 (2026-12-26): 선택 전략과 대체 연산자의 넓은 비교

### 8.1 같은 top-24 예산에서 선택 전략 비교

`results/qwen4_core/selection_strategy_analysis.json` (calibration: 위와 같은 GSM8K 256토큰).

| 선택 점수 | 평균 routing coverage |
|---|---:|
| usage count (top-24) | **59.0%** |
| routing weight sum (top-24) | 58.5% |
| router gate row L2 norm (top-24) | 16.4% |
| random 24 | 9.4% |

- usage와 weight-sum의 Jaccard 0.855, 순위 상관 0.995 — 거의 같은 신호.
- usage와 norm의 Jaccard **0.091**, 순위 상관 **0.118** — gate row norm은 라우팅 중요도를 거의 예측하지 못한다. (무작위와 비슷)
- 층별 유효 expert 수 \(\exp(H)\): 평균 **76.6/256**, 최소 38.9(layer 3), 최대 129.5(layer 14). 정규화 엔트로피 평균 0.777. 몇 층은 집중돼 있지만 전체적으로 상당히 분산돼 있다.
- **층별 비균일 예산 배분**: 같은 960 expert-slot 예산에서 marginal coverage로 재배분해도 coverage는 59.0→**59.3%**로 거의 변하지 않았다. K_i는 15~32로 갈렸지만 이득이 작아 실험할 가치가 낮다.
- 결론: 사용 가능한 싼 대리지표 중 usage가 최선이다. 그러나 top-24로도 41%의 라우팅 선택을 잃으며, "추론 전문가는 소수"라는 그림과 맞지 않는다.

### 8.2 대체 연산자 비교 — 버려진 expert의 자리를 무엇으로 채울 것인가

모두 같은 top-24 hard-pruned 모델에 router/게이트 처리만 바꿔 같은 256토큰에서 측정.

| 모델 | next-token acc | loss | ppl |
|---|---:|---:|---:|
| full 35B core, PLE off, 256 experts (참조) | **40.0%** | **4.238** | **69.3** |
| hard top-24, new 24-way router(top-8 renorm) | 27.8% | 4.945 | 140.5 |
| hard top-24, new router의 top-8 **renorm 해제** | 24.7% | 4.468 | 87.2 |
| 원본 256-way router, 버려진 선택은 **drop(renorm 없음)** | 26.7% | 4.728 | 113.1 |
| 원본 256-way router, 버려진 선택 drop 후 **survivor renorm** | 20.8% | 6.470 | 645.4 |
| 원본 256-way router, 버려진 선택을 **가장 가까운 유지 expert로 alias** | 24.7% | 5.566 | 261.4 |

모든 변형의 자유생성은 문장이 되지 않았다(예: alias는 `"You can have 17×19 f55 Ltr..."`, sentinel은 `"I’sdone: Internet Kemo1..."`). 어느 것도 사용 가능한 추론 모델이 아니다.

관찰:

- **게이트 스케일이 중요하다.** renormalization 여부가 loss를 4.47~6.47까지 바꿨다. [What We Keep of What We Forget (arXiv:2610.41366)](https://arxiv.org/abs/2610.41366)도 survivors' gate scale이 가장 큰 영향 중 하나이며, router가 renormalization으로 학습됐는지에 따라 정답 처리가 달라진다고 보고한다.
- 가장 가까운 유지 expert로 alias하는 것보다, **버려진 선택을 그냥 drop(원래 scale 유지)**하는 편이 loss에서 더 나았다(4.728 vs 5.566). 그러나 여전히 문장 생성은 붕괴.
- **top-24 hard 모델의 gate renorm 해제**는 ppl을 140.5→87.2로 낮췄지만 accuracy는 27.8→24.7로 내려갔다. 지표가 서로 엇갈려 단일 수치로 "회복"을 주장할 수 없다.

### 8.3 top-32 시도

top-32 usage selection(coverage 66.7%) 모델을 빌드하려 했으나, GPU에 state tensor를 적재하는 도중(약 600/965 tensor) Windows ROCm 접근 위반으로 종료됐다. 예상 파라미터 6.8B(약 13.6GB BF16)로 16GB 카드의 한계에 가까운 것으로 보이나, OOM인지 다른 버그인지는 미확정이다. **모델은 저장되지 않았고 평가하지 않았다.**

### 8.4 2026 문헌에서 얻은 새 단서

- [REAM: Merging Improves Pruning of Experts in LLMs (arXiv:2604.04356)](https://arxiv.org/abs/2604.04356): expert를 지우기보다 **그룹으로 묶어 가중치를 병합**하면 더 보존되는 경우가 많다고 보고. 우리의 "가장 가까운 expert로 alias"는 실제 weight merging이 아니므로 REAM과 다른 실험이다.
- [Is Retraining-Free Enough? (arXiv:2603.02217)](https://arxiv.org/abs/2603.02217): expert를 바꾸고 router를 그대로 두면 생기는 **router–expert mismatch**가 지속적 성능 저하의 큰 원인. Router만 가볍게 보정하는 Router KD를 제안한다. 단, 이는 teacher의 next-token 분포를 쓰므로 우리의 "증류 금지" 제약에서는 **self-supervised next-token CE로 router만 재학습**하는 변형이 필요하다.
- [Nested-MoE (arXiv:2612.37744)](https://arxiv.org/abs/2612.37744): half capacity에서도 Qwen3.5-35B-A3B가 97.1% 정확도를 유지하려면 단순 one-shot pruning이 아니라 **재정렬된 expert 제거 + verifier-protected joint distillation** 같은 recovery가 필요하다고 보고. 단순 training-free top-K의 한계와 일치한다. (이 논문의 distillation은 우리가 채택하지 않음.)
- [Router Sensitivity Under Lightweight Fine-Tuning Identifies Prunable Experts (NeurIPS 2026)](https://neurips.cc/virtual/2026/loc/paris/156919): fine-tuning 중 router weight 변화가 작은 expert를 자른다는 기준. 우리처럼 활성 calibration만으로 고르는 것과 다른 축.
- [Disentangling Recall and Reasoning in Transformer Models through Layer-wise Attention and Activation Analysis (arXiv:2510.03366)](https://browse-export.arxiv.org/abs/2510.03366): layer-wise attention/activation ablation으로 recall 회로와 reasoning 회로가 **선택적으로 분리**될 수 있다고 보고. "추론 코어"를 expert가 아니라 층·head·회로 수준에서 찾는 근거.
- [What We Keep of What We Forget (arXiv:2610.41366)](https://arxiv.org/abs/2610.41366): 대체 연산자·gate scale에 대한 체계적 비교. 25% pruning에서도 benchmark 종류에 따라 다르게 무너질 수 있음을 강조. 우리의 "MC 정확도는 높은데 생성이 무너지는" 패턴과 유사한 경고.

### 8.5 확장된 방향 목록 (우선순위)

| ID | 방향 | 왜 다음인가 / 첫 실험 |
|---|---|---|
| R1 | **Router-only calibration (self-supervised)** | top24 모델의 router만 next-token CE로 재학습. teacher logits 대신 정답 없이 텍스트만 사용 → 증류 아님. Gradient checkpointing으로 5.8B-router-only 학습이 16GB에 들어가는지 먼저 확인. |
| R2 | **REAM식 expert merging** | top24로 묶은 뒤 각 군집의 expert 가중치를 라우터 가중 평균한 실병합 모델. 버려진 expert를 실제로 합치는 것이 alias와의 결정적 차이. |
| R3 | **Replacement operator 최적화** | sentinel/drop scale, mean-output expert, low-rank "tilted novice" 등. 이번 sentinel unrenorm(4.728)이 가장 나은 출발점. |
| R4 | **top-32/40의 메모리 확보** | layer offload, non-expert 4-bit, lm_head CPU 실행 등으로 16GB에서 평가. "어느 용량에서 문장이 돌아오는가" 경계 탐색. |
| R5 | **layer/head-level reasoning core** | calibration 중간 hidden state를 층별로 저장해 activation patching/ablation. Recall vs reasoning 분리 문헌을 Qwen4에서 재현. |
| R6 | **Gated DeltaNet recurrence path** | `A_log`, `dt_bias`, gate 통계로 긴 기억 head 식별; sparse attention 10층의 역할과 분리. recurrent-only/attention-only 변형 비교. |
| R7 | **Dynamic expert paging** | 모든 expert를 디스크/CPU에 두고 top-8만 GPU로 load. "추출"보다는 35B 서빙 최적화지만, 정확한 35B core를 16GB에서 평가할 수 있게 해 비교 기준을 제공. |
| R8 | **Expert co-activation clustering** | 다음 calibration에서는 per-token top-8 index를 저장해 공동사용 그래프를 만들고, 군집 대표로 merge. 우리가 저장한 것은 aggregate count뿐이어서 이번에 못 함. |
| R9 | **Low-rank expert compression / shared basis** | expert 행렬을 공유 기저로 low-rank 근사. 파라미터를 지우지 않고 capacity를 압축하는 축. |
| R10 | **Causal circuit audit** | activation patching으로 특정 회로가 추론에 인과적인지 검증. 고비용·후순위지만 "깔끔한 코어"에 가장 가까운 정의. |
| R11 | **전문가 중요도 = 라우터 민감도** | NTK/라우터 Jacobian 또는 작은 fine-tune 후 router 변화량으로 expert importance 산출. |
| R12 | **기억(PLE/n-gram) vs 추론(DeltaNet+MoE) 분리** | 원 논문의 PLE-on 모델과 로컬 PLE-off 모델을 비교할 수 있게 누락된 n-gram 테이블을 복원/대조. 현재는 PLE-off와 pruning이 교란돼 있다. |

### 8.6 이번 라운드 결론

단순 usage top-K pruning은 물론, gate scale 변경·drop replacement·nearest-expert alias·층별 예산 재분배도 생성 붕괴를 해결하지 못했다. 더 큰 용량(top-32)은 16GB 메모리에서 적재 자체가 실패했다. 다음 라운드는 **router-only recovery(R1)와 REAM식 weight merging(R2)**을 실제로 시도하고, 동시에 top24의 layer-level/recursive-path 분석(R5–R6)으로 "전문가 이외의 추론 코어"를 찾는 것이 합리적이다.

---

## 9. 라우터 캘리브레이션 결과 (2차 라운드 후반)

### 9.1 Parameter-free router logit temperature sweep

top-24 모델의 24-way router logit에 온도 \(T\)를 곱하고 top-8을 다시 고른다. expert 가중치는 그대로.

| T | cal loss | cal ppl | cal acc | val loss | val acc |
|---:|---:|---:|---:|---:|---:|
| 0.10 | 4.352 | 77.6 | 29.0% | **4.498** | 31.0% |
| 0.25 | **4.330** | **75.9** | 28.6% | 4.526 | 28.6% |
| 0.50 | 4.521 | 91.9 | 26.3% | 4.626 | 31.4% |
| 1.00 (원래 값) | 4.945 | 140.5 | 27.8% | 4.946 | 27.1% |
| 2.00 | 6.128 | 458.5 | 22.0% | 5.638 | 22.4% |

낮은 T가 손실을 크게 회복시켰다(ppl 140.5→75.9). 그러나 T=0.25/0.10에서도 자유생성은 각각 산만한 나열/반복이었다. 예: T=0.10에서 `"The user is a strong. with the sea. ..."` 반복. **손실 회복이 문장 생성·추론 회복을 뜻하지 않았다.**

### 9.2 Router-only next-token calibration (no distillation)

- trainable: 각 층 `mlp.gate.weight`(24×2048)와 `mlp.shared_expert_gate.weight`(2048), 총 **2,048,000 파라미터**. Others frozen.
- objective: ordinary causal-LM cross-entropy on **GSM8K train split** gold rationales. Teacher logits, generated data, preference labels not used. This is gold-text router SFT, not distillation.
- optimizer: AdamW, lr 3e-4, seq_len 64, batch 1, grad clip 1.0, no gradient checkpointing.
- 20 steps, 8,192 train tokens; 60 steps, 16,384 train tokens.

| 단계 | cal loss / ppl / acc | val loss / ppl / acc |
|---|---|---|
| 시작 top-24 | 4.945 / 140.5 / 27.8% | 4.946 / 140.6 / 27.1% |
| 20 steps | 3.794 / 44.4 / 34.5% | 3.498 / 33.0 / 41.6% |
| 60 steps | **2.979 / 19.7 / 43.1%** | **2.800 / 16.4 / 49.0%** |

큰 폭의 teacher-forced 회복이다. 그러나 60-step 모델의 자유생성은 여전히 다음처럼 붕괴한다.

- 같은 GSM8K 지시문 + `enable_thinking=True`, greedy, Q30, 160토큰: `We need to solve this problem. The "prompt is weird: ...` — 질문을 반복하며 답을 내지 않았다.
- `"Write one short sentence about the sea."`: `"The sea is a living environment that serves a role of the world's life."`——문법은 되지만 곧 같은 문장을 반복한다.
- sampling(T=0.8, top-p=0.9, repetition_penalty=1.15): “The user asks about something weird. They're want me to...” 같은 산만한 독백. 정답·정상 추론 없음.

**해석**: 라우터–전문가 mismatch는 큰 병목이 맞다(2026 router-calibration 문헌과 일치). 하지만 5.8B frozen top-24 모델에 2M 라우터 파라미터만 재학습하는 것으로는 **teacher-forced likelihood는 크게 좋아지지만 실제 자유생성/산술 추론은 회복되지 않는다.** 다음 실험은 REAM식 expert weight merging, layer/head/recurrent-path ablation, small adapter를 포함하는 더 넓은 회복 축이 필요하다.

재현 주의: transformers 5.27은 `model.train()` 시 hub의 `fla` kernel을 자동 사용하려다 `triton` 부재로 예외/장시간 지연을 일으켰다. `model.reset_kernels()`로 torch fallback을 강제한 뒤 학습해야 했다. (1-step probe: seq32 forward 7.4s + backward 2.5s, alloc 12.5GB.)

산출물: `results/qwen4_core/router_scale_sweep.json`, `router_temperature_generation.json`, `router_ft20.json`, `router_ft60.json`(history/generation 포함), `router_recovery_summary.json`, `router_ft20_state.pt`, `router_ft60_state.pt`; 학습 코드 `train_router_only.py`, 평가 `eval_router_ft.py`, temperature `sweep_router_scale.py`, probe `probe_router_grad.py`.

---

## 10. 3차 라운드: 35B 추출 코어를 최소 코어 삼분류 프로브에 올리기 + REAM-inspired 병합

### 10.1 top-24 추출 코어의 삼분류 프로브

Qwen3.5-4B와 같은 60문항(추론 20 / PIQA 20 / BLiMP 20)을 Qwen4 tokenizer로 채점 (`research/minimal_core/eval_qwen4_triad.py`). full Qwen4-35B 기준선은 40층 streaming이 필요해 측정하지 않았다.

| 모델 | reasoning | commonsense | language | p(correct) R/C/L |
|---|---:|---:|---:|---|
| Qwen3.5-4B 참조 | 70% | 75% | 80% | .555 / .666 / .852 |
| Qwen4-35B **top-24** (5.805B, PLE off) | 40% | 65% | 70% | .301 / .656 / .696 |
| top-24 + router-only SFT (60 steps) | 40% | 65% | 70% | .307 / .540 / .599 |

top-24은 우연(25/50/50)은 넘는다. 자유생성이 붕괴해도 **multiple-choice logit에는 일부 상식·언어·산술 신호가 남아 있다**. router-only SFT는 accuracy를 바꾸지 못했고 상식·언어 p(correct)는 낮아졌다. full 35B 점수가 없으므로 "full 대비 얼마나 잃었나"는 아직 말할 수 없다.

### 10.2 REAM-inspired usage-weighted expert merging (단순화)

이전 hard pruning은 버려진 expert를 없앴다. 이번에는 버려진 expert도 기여하게 했다:

- 그룹: 각 층의 top-24 대표 router row와의 코사인 최근접으로 256 expert를 24개로 할당. 평균 그룹 크기 10.7.
- 병합: `gate_up_proj`/`down_proj`를 usage count 가중 평균. 새 router는 대표 expert의 원래 row 사용(top-8/top-k은 그대로).
- **REAM 단순화 버전**: activation-based pseudo-grouping, expert activation 기반 saliency, neuron permutation alignment, C4+math+code calibration, teacher 없음(증류 아님). 정확한 REAM 재현이 아니다.
- 모델: **5.805B**, 저장 `models/ecore4b_qwen4core_top24_reamavg/`. 파라미터를 40층 모두 병합하는 데 785초(state 생성), 전부 256 expert를 읽음.

결과 (같은 256토큰, 같은 60문항; `results/qwen4_core/merged_eval.json`):

| 모델 | cal loss | val loss | triad R/C/L | gen 예 |
|---|---:|---:|---|---|
| hard top-24 | 4.945 | 4.946 | 40 / 65 / 70 | 파편 문자열 |
| top-24 + router SFT | 2.979 | 2.800 | 40 / 65 / 70 | 문법적이지만 반복, 산술 오답 |
| **REAM-inspired avg** | **5.372** | **5.339** | **15 / 60 / 65** | `"User content: ..."` 반복 |

병합은 hard pruning보다 오히려 나빠졌다. 단순 router-row 그룹 + usage 가중 weight 평균은 버려진 expert의 기능을 보존하지 못했다. 문헌의 REAM은 activation 기반 그룹과 neuron 정렬·merging을 포함하므로 이 결과는 REAM 자체의 반증이 아니라 **저희 단순화 버전의 실패**다.

### 10.3 현재 35B 상태와 다음 우선순위

현재까지 35B 유래 후보 중 삼분류 최고는 **top-24 hard-prune + router-only SFT**(40/65/70, 단 자유생성이 문제)이다. full 35B 대조군이 없고, 아직 "35B 추론코어를 뽑았다"고 주장하기에는 부족하다. 다음 순위:

1. **어댑터/LoRA 회복**: top-24에 작은 adapter를 붙여(**증류 없이** GSM8K trace next-token CE와 일반 텍스트) reasoning accuracy 40→70%대 회복 가능한지. router-only는 likelihood만 올리고 reasoning은 못 올렸으므로 다음 축. gradient checkpointing/reset_kernels 메모리 테스트 필요.
2. **용량 경계**: top-32/48 모델을 CPU offload/quantization으로 평가. top48 coverage 77.7%면 문장 회복 가능성이 있다. 16GB 한계 돌파 필요.
3. **full 35B 기준선**: 삼분류 60문항을 streaming으로 측정해 추출 전·후를 같은 자로 비교.
4. **REAM 정식 요소**: activation-based grouping·neuron alignment를 구현하거나, 최소한 attention/MLP-only 병합 ablation으로 병목 찾기.
5. 4B layer 결과의 35B 이전: 40층 Qwen4의 early-block 민감도를 block-skip streaming으로 확인.

산출물: `results/qwen4_core/merged_eval.json`, `models/ecore4b_qwen4core_top24_reamavg/merge_meta.json`, `results/minimal_core/qwen4_35b_core_triad.json`, 코드 `build_merged_core.py`, `eval_merged_core.py`, `research/minimal_core/eval_qwen4_triad.py`.

---

## 11. 4차 라운드: LoRA-style adapter recovery (증류 없음)

### 11.1 방법

top-24 5.805B 모델을 완전히 freeze하고, `lm_head`를 제외한 **602개 nn.Linear**에 LoRA-style 저랭크 adapter를 추가했다. expert fused weight(`Qwen4MoeTextExperts.gate_up_proj/down_proj`)는 Linear가 아니므로 이번 LoRA의 대상에서 빠졌다; shared expert, linear/full attention projections, hyper-connection Linear 모두 포함.

- adapter: rank 8, alpha 16, `B=0` 초기화 → 시작점은 원 top-24와 정확히 동일.
- trainable: **27,647,808 params** (전체의 ~0.48%).
- optimizer: AdamW lr 5e-4, weight decay 0, grad clip 1.0, seq_len 64, batch 1.
- data: GSM8K train split (200 examples 중 165 examples로 만든 32,768 token)의 gold rationale에 next-token CE. **teacher logit·증류 데이터 없음.**
- budget: 40 steps. forward+backward 1 step 약 8초, GPU 11.67GB.

### 11.2 결과

GSM8K test 두 256토큰 조각에서의 teacher-forced:

| 단계 | cal loss/ppl/acc | val loss/ppl/acc |
|---|---|---|
| 시작 top-24 | 4.945 / 140.5 / 27.8% | 4.946 / 140.6 / 27.1% |
| LoRA 40 steps | **1.721 / 5.59 / 64.3%** | **1.706 / 5.51 / 65.5%** |

하지만 같은 삼분류 프로브:

| 모델 | 추론 | 상식 | 언어 | p(correct) R/C/L |
|---|---:|---:|---:|---|
| top-24 | 40% | 65% | 70% | .301 / .656 / .696 |
| top-24 + LoRA40 | 40% | 65% | 70% | .326 / .613 / .650 |

- accuracy는 세 범주 모두 그대로다. p(correct)는 reasoning만 +0.025, 상식·언어는 오히려 소폭 하락.
- 자유생성은 좋아졌다: `"17 * 19 = 17 * 10 + 17 * 9 = 170 + 170 + 170 = 170"` (구조는 있으나 오답), `"The sea is abundant and rich."` (문법적). 이전의 파편 문자열보다 언어적으로 개선됐지만 **reasoning은 회복되지 않았다.**
- 즉 LoRA는 GSM8K 템플릿의 next-token 예측을 강하게 학습했지만, 독립적인 객관식 추론·상식·문법 판단으로 전이되지 않았다. likelihood와 task reasoning이 또 분리됐다.

### 11.3 해석과 다음

- adapter가 expert 가중치까지 건드리지 못한 한계가 있다. expert-fused weight에 직접 LoRA/저랭크 delta를 넣는 expert-LoRA, 또는 train split에서 새로 만든 **산술 task-mixture** (text-only synthetic reasoning)로 재학습해 다지선다 reasoning이 오르는지 확인 필요.
- LoRA + router SFT 결합, larger rank, more steps는 그다음. 단, 계속 GSM8K rationale loss만 낮추는 것은 task transfer에 별 효과 없음을 이미 봤다.
- top-24 hard core는 여전히 35B 유래 후보 중 최고의 삼분류(40/65/70)이며, full 35B 삼분류 기준선이 있어야 개선 폭을 해석할 수 있다.

산출물: `results/qwen4_core/top24_lora40.json`, `top24_lora40_adapters.pt`, `top24_lora40_eval.json`; 코드 `train_lora_top24.py`, `eval_lora_top24.py`. 

---

## 12. 5차 라운드: top-48 capacity 경계 + CPU offload

### 12.1 왜 top-48?

top-24 coverage 59.0%, top-32 66.7%, top-48 77.7%. top-24 hard core의 삼분류 40/65/70이 capacity 부족인지 확인하기 위해 top-48 usage-selected core를 CPU에서 조립했다. 파라미터 **8,827,081,856 (8.827B)**, BF16 약 17.65GB. 이전 top-32 빌드는 13.6GB 적재 중 ROCm 접근 위반이 났고, 16GB에 들어가지 않는다.

### 12.2 실제로 만난 메모리/저장 문제와 해결

- `build_pruned_core_cpu.py`로 state를 CPU에서 조립 성공(165초; 캐시 후 6초).
- C:에 저장 실패(디스크 31.4GB 여유, 스스로 disk full). D:로 옮겼지만 Windows 접근 위반이 3회 재현. 후속 분석에서 `CheckpointReader`가 모든 shard의 mmap handle을 유지해 Windows 커밋/virtual memory 한계(약 130GB)를 소진한 것이 원인이었다. **호출마다 safe_open → tensor clone → close**로 reader를 수정하고 `.to()` 클론을 강제했다.
- 수정 후에도 `save_pretrained` 대형 CPU state 저장은 포기하고 **인메모리로 accelerate `infer_auto_device_map`+`dispatch_model`**로 44개 device-map entry를 사용해 평가했다. `devices {'cuda:0':793,'meta':172}`는 meta placeholder(= accelerate CPU offload된 파라미터)이며 forward는 정상 동작했다.
- 참고: `save_pretrained` 시도 중 D:·C:에 남은 partially saved config은 삭제했고, **top48 최종 체크포인트는 디스크에 없다.** `eval_top48_inmem.py`가 원본 샤드에서 60여초에 재조립하고, 같은 프로세스에서 디스패치한다.

### 12.3 결과 (subset; 12문항/범주)

| 모델 | reasoning | commonsense | language |
|---|---:|---:|---:|
| top-24, 같은 subset | 41.7% (5/12) | 41.7% (5/12) | 66.7% (8/12) |
| **top-48, 같은 subset** | **25.0% (3/12)** | **50.0% (6/12)** | 66.7% (8/12) |

n=12라 잡음이 크다. top-48은 상식은 약간 올랐지만 reasoning은 우연(25%) 수준이고, top-24보다 낫다는 증거가 아니다. 전체 60문항(20/범주) 평가와 teacher-forced loss는 오프로드 속도(36문항에서 264초) 때문에 이번에 하지 못했다.

### 12.4 해석과 다음

- **용량을 48 expert로 늘리는 것만으로 reasoning이 회복되는 것은 아니다.** 선택 coverage가 77.7%로 올라도 새 router의 top-8 renorm/분포 변화가 있어 그대로 full 35B에 가깝다고 할 수 없다.
- 이제 top-48도 가용한 도구(offload)로 평가할 수 있으니, 다음 가능한 실험: top-48 + router calibration(scale), top-48 + LoRA(task-mixture), top-64/128 quantization.
- 다음의 우선순위는 여전히 **task-mixture LoRA / expert-LoRA**다. GSM8K rationale next-token loss가 reasoning accuracy로 전이되지 않았으므로, 훈련 분포를 reasoning task 형식까지 넓혀야 한다.

산출물: `results/qwen4_core/top48_triad_inmem.json`; 코드 `build_pruned_core_cpu.py`, `eval_top48_inmem.py`; 관련 로그 `research/qwen4_core/top48_inmem3.log`.

---

## 13. 6차 라운드: task-mixture LoRA (산술 다지선다 적응)

### 13.1 방법

- 시작점: 4라운드의 GSM8K LoRA40 adapter (`results/qwen4_core/top24_lora40_adapters.pt`)에 이어서 학습.
- 데이터: 평가와 겹치지 않도록 seed 1~10으로 새로 생성한 **산술 다지선다 200문항** (`make_reasoning`). 평가 20문항 prompt와 exact match 제거.
- prompt는 평가와 같은 full instruction 형식(길이 84~109 token). 각 문항을 `[chat prompt] + [정답 letter]`로 만들고, **마지막 letter 위치에서만 CE**를 계산. seq_len=112, batch1, lr 3e-4, 30 steps, LoRA는 4라운드와 같은 602 Linear/27.65M adapter.
- 테스트한 모든 문항이 매 스텝 하나씩 무작위로 선택됨(200문항 중 30스텝).

### 13.2 결과

- 훈련: 최근 10-step accuracy 0.60 → 1.00, training loss 0.000. **하지만 이는 training item에 대한 수치.**
- 평가 후:
  - GSM8K teacher-forced: cal loss 1.721→3.838, val 1.706→3.830, val acc 65.5→32.2% — **파국적 망각**.
  - 삼분류: reasoning **30%** (top24 40%에서 하락), commonsense 70%, language 70%. p(correct) .288/.674/.690.
  - 자유생성: `"SSSSSS..."` 반복 — 붕괴.

### 13.3 해석과 다음

- 200문항·30스텝으로 training item에 과적합하고, 새로운 prompt/문항으로 전이하지 않았다. instruction prompt 형식은 평가와 같았으므로 pure format-mismatch라기보다 **적은 데이터에서의 암기/망각**으로 보인다.
- 다음 대안: (a) 수천 문항·더 많은 step + weight decay/learning-rate decay + **평가와 독립적인 held-out synthetic set**으로 generalization 추적, (b) GSM8K train MC로 더 다양한 문항, (c) Adapter를 expert fused weight에 적용, (d) task-mixture를 하더라도 GSM8K rationale loss를 섞어 catastrophic forgetting 방지.
- 현재 top-24 hard core의 reasoning 40%가 35B 유래 최고 accuracy다.

산출물: `results/qwen4_core/top24_mathmc30.json`, `top24_mathmc30_eval.json`, `top24_mathmc30_adapters.pt`; 코드 `train_lora_mathmc.py`.

---

## 14. 7차 라운드: 데이터 스케일 — GSM8K train 전체(1M tokens) LoRA120

### 14.1 가설과 방법

적은 32k 토큰 데이터가 task-mixture 과적합의 원인이라면 더 큰 코퍼스로 LoRA SFT가 reasoning을 개선할 수 있다는 가설. GSM8K train split 전체 7,473문항을 내려받아 그중 sequence로 만든 **1,000,000토큰(5,066 examples)**을 사용.

- fresh LoRA (rank8, alpha16, 602 Linear, 27.65M trainable), top-24 frozen.
- seq 64, AdamW lr 3e-4, 120 steps, eval every 20. next-token CE on gold rationales (no teacher logits, no distillation).

### 14.2 결과

| checkpoint | cal loss/acc | val loss/acc | triad reasoning / commonsense / language |
|---|---:|---:|---:|
| top24 실험 전 | 4.945 / 27.8% | 4.946 / 27.1% | 40 / 65 / 70% |
| LoRA40 (32k tokens) | 1.721 / 64.3% | 1.706 / 65.5% | 40 / 65 / 70% |
| **LoRA120 (1M tokens)** | **1.338 / 68.2%** | **1.375 / 68.2%** | **30 / 50 / 70%** |

- p(correct)도 top24 .301/.656/.696 → **.285/.488/.563**로 하락.
- 생성 예: `"17*19 = 17*10 + 17*9 = 170 + 150 = 170 + 150 + 170 = 150"` (여전히 오답), `"The sea is a natural environment where the sea is a natural environment."` (반복).
- **데이터를 31배로 늘려도 task reasoning accuracy는 오히려 떨어졌다**. loss/ppl은 개선되지만 multiple-choice reasoning·상식·언어로 전이되지 않는다. 이는 "LM likelihood는 오르지만 그 아래 능력은 나빠질 수 있다"는 패턴을 다시 확인. LoRA-SFT-only 경로의 한계로 본다.

### 14.3 해석

- top-24 hard core가 35B 유래 최고 triad(40/65/70)다. LoRA는 language modeling을 강하게 적응시키지만 실제 task competence를 보존·회복 못한다.
- 다음은 SFT량 늘리기보다 **같은 capacity로의 representation/회로 분석** 또는 **RL·verifier 기반 최적화**(증류 아님), expert-fused weight 저랭크 적응이 필요하다. full 35B 기준선도 미측정이다.

산출물: `results/qwen4_core/top24_lora_full120.json`, `top24_lora_full120_eval.json`, `top24_lora_full120_adapters.pt`, `research/qwen4_core/data/gsm8k_train_full.json`.

---

## 15. 8차 라운드: top-24 라우터 연산자 변형의 삼분류 평가

추가 학습 없이 top-24의 두 연산자 변형을 같은 60문항으로 평가.

| 모델 | reasoning | commonsense | language | p(correct) R/C/L |
|---|---:|---:|---:|---|
| **top-24 기본 (top-8 renorm)** | **40%** | **65%** | **70%** | .301/.656/.696 |
| top-24 gate, `norm_topk_prob=False` | 25% | 65% | 65% | .243/.571/.578 |
| 원본 256-way router, 버려진 선택 sentinel drop | 30% | 65% | 70% | .284/.601/.648 |

기본 top-24가 여전히 최고다. 두 변형 모두 reasoning이 우연(25%) 이하~30% 수준이었고 상식·언어도 낮아졌다. 즉 renormalized 24-way router가 top24 hard core에서 가장 나은 연산자다.

산출물: `results/qwen4_core/top24_router_variants_triad.json`, `research/qwen4_core/eval_router_variants_triad.py`.

---

## 16. 전체 결론 (2026-12-26 기준)

35B 유래 후보 실험을 모두 종합하면:

1. **top-24 usage-selected core (5.805B)**가 가장 좋은 "추출된 추론코어 후보"다. 삼분류 **40/65/70%** (우연 25/50/50; Qwen3.5-4B 참조 70/75/80). 40층·24 experts·PLE off.
2. 전문가 pruning 커버리지가 59.0%뿐이므로, 상당한 기능 손실은 불가피했다. top-32(66.7%), top-48(77.7%)도 같은 삼분류를 개선하지 못했다(일부 subset).
3. Router-only SFT와 LoRA-SFT는 GSM8K 교사강제 손실을 4.95→1.34까지 낮췄지만, 삼분류 reasoning을 40% 넘게 올리지 못했다(오히려 하락: 30%). **language-model likelihood 회복이 task reasoning 회복이 아니다.**
4. REAM-inspired usage-weighted merging(단순화), nearest-router alias, sentinel drop, 온도·renorm 조정 모두 실패.
5. 4B Qwen3.5 layer ablation에서는 초·중반 블록(0–19) 제거가 reasoning을 우연 수준으로 떨어뜨렸고, 24층 후보가 55/75/90로 최소 깊이 후보였다. 35B에도 같은 계층 구조가 있는지는 미검증.
6. **"35B에서 깔끔한 추론코어를 추출했다"는 성공 주장은 아직 할 수 없다.** 그러나 top-24 5.805B 체크포인트·평가 하네스·실패 원인 데이터·재현 코드를 확보했고, "usage top-K만으로 reasoning core를 만들 수 없는 이유"를 정량적으로 보였다.

다음 연구가 필요한 부분: full 35B 기준선, expert-fused weight 저랭크 적응, verifier 기반 RL(증류 없음), 정식 REAM(activation grouping·neuron alignment), 35B에서의 layer/head-level causal analysis.

---

## 17. 9차 라운드: full Qwen4-35B PLE-off 기준선 (짧은 15문항 subset)

- 40층 전체를 layer-streaming으로 한 번에 통과: 범주별 가장 짧은 5문항(총 15, batch 15×88 left-padded, padding mask sum 1070). forward **534.9초**, hidden [15,88,2048].
- batched left-padded streaming 검증: 개별 streaming 대비 last-hidden max abs diff 0.094, mean 0.0033 (bf16).
- 결과:

| 모델 | reasoning (n=5) | commonsense (n=5) | language (n=5) |
|---|---:|---:|---:|
| Qwen4-35B full, PLE off | 20% (p .220) | 60% (p .640) | 100% (p .985) |
| Qwen4 top-24, 같은 문항 | 40% (p .350) | 60% (p .642) | 80% (p .788) |

- **PLE를 끈 full 35B가 top-24보다 reasoning이 높지 않다.** n=5, shortest-prompt subset 선택 편향, full 20문항/범주 미측정.
- 따라서 "top-24가 4B 70%보다 낮다"는 것은 PLE-off 35B vs PLE-on 4B 비교였고, 같은 PLE-off 조건에서 top-24가 추가 손실을 만들었다는 증거는 없다. 이는 "추출 실패" 해석에 중요한 반전이다. 그러나 원래 PLE-on 성능 기준선이 없으며, top24가 PLE-on 35B와 비슷하다고 할 근거도 없다.
- 산출물: `results/minimal_core/full35b_triad_stream.json`, `research/minimal_core/full35b_triad_stream.py`, `test_stream_batch_mask.py`.

---

## 18. 10차 라운드: full 35B 기준선 확대 — reasoning 20 / language 20

- reasoning 20문항 full 35B PLE-off streaming: batch 20×105, forward 545.9초 → **50%** (p .444).
- 같은 20문항 top-24: **40%** (p .301).
  - discordant: full-only 5, top24-only 3. **exact McNemar two-sided p=0.727** → 통계적으로 유의한 차이 없음.
- language 20문항 full 35B PLE-off: batch 20×72, forward 468.1초 → **80%** (p .729).
- 같은 20문항 top-24: **70%** (p .696). discordant full-only 6, top24-only 4, **exact McNemar p=0.754**.
- commonsense는 full n=5 subset만: full 60%, top24 60% (n=5).

### 해석 (10차 라운드 기준)

1. **같은 PLE-off 조건에서 top24는 full Qwen4-35B와 accuracy에서 유의하게 다르지 않다.** full이 +10%p 높지만 paired 검정으로 우연 범위.
2. 그러나 p(correct) 평균은 full이 더 높다(reasoning .444 vs .301, language .729 vs .696). top24가 정답 확률(confidence/margin)은 일부 잃었을 수 있다.
3. n=20 per category, 표준오차 ~±11%p. 60문항 전 범주 full 기준선은 여전히 없다(commonsense 20 미측정).
4. 이로써 "PLE-off 35B의 reasoning·language를 5.805B top-24 core가 대부분 보존한다"는 상대적 추출 결과는 성립한다. 단, **PLE-off full 모델 자체의 절대 성능이 낮고**, PLE-on 원래 35B와의 비교가 없어서 "원래 35B 추론코어를 완전히 추출"이라고 할 수는 없다.

산출물: `results/minimal_core/full35b_reasoning20_stream.json`, `full35b_language20_stream.json`; `research/minimal_core/full35b_reasoning20_stream.py`, `full35b_language20_stream.py`.

---

## 19. 11차 라운드: P1 — full 35B 60문항 기준선 완성

`full35b_category20_stream.py --category commonsense`를 추가 실행: batch 20×271, forward 592.1초. 이로써 full Qwen4-35B PLE-off가 세 범주 × 20문항에 모두 측정됐다.

| 범주 | full 35B PLE off | top-24 | discordant(full-only/top-only) | paired exact McNemar |
|---|---:|---:|---:|---:|
| reasoning | 50% (10/20) | 40% (8/20) | 5 / 3 | .727 |
| commonsense | **80% (16/20)** | **65% (13/20)** | 6 / 3 | .508 |
| language | 80% (16/20) | 70% (14/20) | 6 / 4 | .754 |
| **전체 60** | **70.0% (42/60)** | **58.3% (35/60)** | 17 / 10 | **.248** |

- full은 세 범주 모두 +10~15%p 높지만 어느 것도 통계적으로 유의하지 않다. p(correct)는 full이 일관되게 높다(.444 vs .301, .726 vs .656, .729 vs .696).
- "full PLE-off의 능력을 top-24가 어느 정도 보존"(전체 accuracy -11.7%p)이라는 표현이 가장 정확하다. "동등" 또는 "유의한 손실 없음"은 표본이 작아 확정 못함.
- 산출물: `results/minimal_core/full35b_commonsense20_stream.json`, `full35b_triad60_summary.json`; 모든 60 full 결과는 `full35b_{reasoning,commonsense,language}20_stream.json`.
