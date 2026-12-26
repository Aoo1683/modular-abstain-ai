# 추론 코어 + 최소 상식·언어 직관 프로브 (2026-12-26)

## 목적

"추론코어와 (그리고 상식, 언어적 직관 최소한)만 남기는 테스트"를 하기 위해, 먼저 **세 능력을 분리 측정하는 작은 프로브**와 **층을 인과적으로 제거하는 ablation**을 만들었다. 모델은 E-CoRe-4B의 백본인 Qwen3.5-4B (32층, language 4B, Apache-2.0)를 사용했다. 이 문서의 결과는 **개입 전 모델 해부**이며, 아직 "최소 추론코어" 모델이나 학습된 E-CoRe 에이전트의 성능이 아니다.

## 1. 세 갈래 프로브

한 번의 next-token 선택으로 채점하도록 모든 항목을 객관식으로 만들었다. 옵션 순서는 고정 시드로 섞었고, 새 토큰을 하나만 생성해 A/B/C/D 로짓 중 정답 보기의 확률을 본다. (thinking off, Qwen3.5 chat template)

| 범주 | 문항 수 | 출처 | 형식 | 우연 |
|---|---:|---|---|---:|
| 추론 (reasoning) | 20 | 자체 생성: 덧셈·곱셈·연산 순서·응용 문장제 10개 템플릿 × 2 | 4지선다 | 25% |
| 상식 (commonsense) | 20 | PIQA validation에서 고정 시드 추출 | 2지선다 (goal + 두 해결) | 50% |
| 언어 (language) | 20 | BLiMP 5개 현상 × 4쌍: anaphor_number_agreement, determiner_noun_agreement_1, regular_plural_subject_verb_agreement_1, wh_island, principle_A_case_1 | 2지선다 (문법 문장 vs 비문) | 50% |

데이터: `research/minimal_core/data/probe_triad.json`; 생성: `research/minimal_core/build_probe_triad.py`; 채점: `research/minimal_core/eval_triad.py`.

### Baseline (Qwen3.5-4B, sdpa, bf16)

| 범주 | accuracy | average P(correct option) |
|---|---:|---:|
| reasoning | 14/20 = **70%** | 0.555 |
| commonsense | 15/20 = **75%** | 0.666 |
| language | 16/20 = **80%** | 0.852 |

같은 baseline을 두 번 독립 실행했고 정확도가 동일하게 재현됐다. n=20/범주이므로 정확도의 표본오차는 대략 ±10%p이고, 작은 차이는 무시해야 한다.

## 2. 층 블록 ablation

`research/minimal_core/layer_ablation.py`: 모델은 한 번만 올리고, 4층 블록을 forward hook으로 입력 hidden으로 대체(skip)해 평가했다. 즉 해당 반복 블록의 attention/MLP/잔차 기여를 0으로 만든다.

### 2.1 블록을 하나씩 제거했을 때

| 제거한 블록 | 층 | reasoning | commonsense | language |
|---|---|---:|---:|---:|
| 없음 (baseline) | — | **70** | **75** | **80** |
| block 0 | 0–3 | 25 | 65 | 70 |
| block 1 | 4–7 | 35 | 65 | 65 |
| block 2 | 8–11 | 25 | 65 | 60 |
| block 3 | 12–15 | 30 | 70 | 60 |
| block 4 | 16–19 | 30 | 50 | 55 |
| block 5 | 20–23 | 55 | 75 | 100* |
| block 6 | 24–27 | 70 | 70 | 80 |
| block 7 | 28–31 | 60 | 80 | 90* |

*값은 n=20의 평가라 10%p = 2문항 차이다. language의 80→100 같은 증가는 개선이라기보다 **시드/형식 선택 편향을 포함할 수 있는 잡음**으로 본다.

- **초·중반 블록 0–4 (층 0–19)** 중 어느 하나를 제거해도 reasoning이 25–35%로 **우연(25%) 수준으로 떨어진다**. 같은 조건에서 commonsense는 50–70%, language는 55–70%로 남는다.
- 반면 후반 블록 5–7은 reasoning 손실이 상대적으로 작고(특히 block 6은 70% 유지), language/commonsense도 유지된다.
- 수치상 "추론이 더 민감하다"는 형태지만, 상식·문법도 block 4 제거에서 50/55%까지 내려가는 등 **완전히 분리된 모듈은 아니다.**

### 2.2 어텐션 유형과 큰 부분집합

| 조건 | reasoning | commonsense | language |
|---|---:|---:|---:|
| baseline | 70 | 75 | 80 |
| full attention 8개 전부 제거 | 35 | 50 | 40 |
| linear attention 24개 전부 제거 | 25 | 50 | 40 |
| 앞 16층만 유지 | 40 | 65 | 55 |
| 뒤 16층만 유지 | 25 | 35 | 45 |
| 홀수 블록만 유지 | 30 | 50 | 55 |
| 짝수 블록만 유지 | 30 | 60 | 65 |
| block 7 제거 (28층) | 60 | 80 | 90* |
| block 6–7 제거 (24층) | **55** | **75** | **90*** |
| block 5–7 제거 (20층) | 30 | 65 | 70 |

- **full attention 8층 제거**와 **linear attention 24층 제거** 중 어느 한쪽이라도 모든 범주를 크게 무너뜨린다. Qwen3.5의 hybrid recurrence는 어느 한 종류만으로 충분하지 않다.
- 24층(층 0–23 유지, 후반 2블록 제거)이 이번 조건 중 가장 적은 용량으로 기준에 가까운 후보다. reasoning 70→55%, commonsense 75% 유지, language 80→90%(잡음 가능). 
- 20층에서는 reasoning이 30%로 우연 수준이 되어 **최소 후보로 채택하지 않는다.** 이 실험 안에서 "추론 유지 최소 깊이"는 24층이다. 단, 이는 층 skip만의 결과이고 24층 모델을 별도 체크포인트로 저장하지는 않았다(in-memory hook).

### 2.3 p(correct option) 확인

reasoning의 정답 확률 평균은 baseline 0.555 → 초반 블록 0–4 제거 평균 약 0.266 (4지선다 우연 0.25에 근접) → 24층 후보 0.464. commonsense 0.666 → 0.591 → 0.749. language 0.852 → 0.602 → 0.886. accuracy 표와 같은 방향이다.

## 3. 해석 (현재 증거 범위)

1. **부분적 이중해리**: 초반 대부분 블록을 제거하면 산술 추론이 우연 수준으로 먼저 무너지는 반면, 상식·문법은 상대적으로 더 견딘다. "추론은 앞/중반 회로에 더 의존적"이라는 가설을 지지한다.
2. **깔끔한 분리는 아니다**: 모든 층은 잔차 스트림과 MLP를 공유하며, early block 제거는 language/commonsense도 10–25%p 낮춘다. "추론만 남기고 상식·언어를 최소화"하는 순수 모듈 분리가 layer 단위에서 성립하지 않는다.
3. **최소 후보는 24층** (0–23): 32층 baseline 대비 reasoning -15%p, commonsense 0, language +10%p(잡음). 20층은 reasoning이 우연 수준으로 붕괴한다. 이후 더 세밀한 단위(head, neuron, expert)가 필요하다.
4. **어텐션 종류는 둘 다 필요**: full-attention만 남기거나 linear-attention만 남기는 것은 모두 붕괴한다.

## 4. 한계

- 문항이 범주당 20개뿐이다. ±10%p를 넘는 효과만 해석해야 하며, 블록별 순위의 5–10%p 차이는 잡음일 수 있다.
- reasoning 프로브는 자체 생성한 짧은 산술 선택지이고, PIQA는 물리 상식의 한 종류이며, BLiMP는 5개 현상만 다룬다. 일반 "추론/상식/언어"로 일반화하지 않는다.
- 객관식으로 답을 편하게 만든 프로브라 모델의 생성 능력/긴 추론을 측정하지 않는다. option letter 확률만 사용한다.
- layer skip은 훈련 없는 인과적 ablation이고, 24층 후보를 회복 학습한 것은 아니다. adapters/router calibration과 결합해야 할 수 있다.
- 전체 언어 성능, QA 성능, 위험성, 다국어 능력은 측정하지 않았다. "최소 상식"의 양을 정량화한 것은 아직 아니다.

## 5. 다음 우선순위

1. **더 큰 독립 프로브** (공개 PIQA/BLiMP held-out + 새로운 산술)로 24층 후보와 baseline을 재검증. 문항 수 40+ per category 목표.
2. 초반 블록 0–4 안에서 **layer/head-level 세분화**: 어떤 attention head·MLP가 reasoning에 필요한가. 전부 necessary인지, 일부만으로 충분한지.
3. **상식/문법에 더 특이적인 회로 찾기**: reasoning은 유지하면서 commonsense·language만 줄일 수 있는 개입(예: 특정 head/MLP/뉴런)을 찾아 "최소한"의 양을 정의.
4. 24층 후보에 **adapter 또는 router-style 경량 회복**을 적용해 reasoning 55→70% 회복 가능한지 (증류 없이).
5. E-CoRe-4B 런타임과 결합해 생성 task에서도 24층 후보가 유효한지 확인.

## 6. 산출물

- `results/minimal_core/baseline_triad.json`, `layer_ablations.json`, `minimal_subsets.json`, `summary.json`
- `research/minimal_core/build_probe_triad.py`, `eval_triad.py`, `layer_ablation.py`, `probe_minimal_subsets.py`
- `research/minimal_core/data/probe_triad.json` (+ PIQA, BLiMP 원본)

재현 명령:

```powershell
.venv-rocm\Scripts\python.exe research\minimal_core\build_probe_triad.py
.venv-rocm\Scripts\python.exe research\minimal_core\eval_triad.py
.venv-rocm\Scripts\python.exe research\minimal_core\layer_ablation.py
.venv-rocm\Scripts\python.exe research\minimal_core\probe_minimal_subsets.py
```

---

## 7. 추출된 Qwen4-35B top-24 코어의 동일 삼분류 프로브 (2026-12-26 추가)

지금까지 만든 실제 35B 유래 코어를 같은 60문항(추론 20/PIQA 20/BLiMP 20)에 적용했다. Qwen4 tokenizer와 chat template (thinking off)으로 같은 prompt를 인코딩하고, A–D letter logit으로 채점했다 (`research/minimal_core/eval_qwen4_triad.py`). **full Qwen4-35B 기준선은 40층 streamed forward가 필요해 이번에 측정하지 않았다**; 아래 비교는 Qwen3.5-4B 참조값과의 맥락일 뿐 동일 모델의 before/after가 아니다.

| 모델 | reasoning acc / p(correct) | commonsense | language |
|---|---:|---:|---:|
| Qwen3.5-4B (참조, 32층) | 70% / .555 | 75% / .666 | 80% / .852 |
| Qwen4-35B top-24 (5.805B, PLE off) | **40% / .301** | **65% / .656** | **70% / .696** |
| top-24 + router-only SFT (60 steps) | 40% / .307 | 65% / .540 | 70% / .599 |

- top-24 코어는 우연(추론 25%, 상식·언어 50%)보다는 높은 선택 능력을 유지하지만, Qwen3.5-4B 참조값(70/75/80)보다 낮다. 자유생성 붕괴와 별개로 **multiple-choice logit 점수에는 일부 신호가 남아 있다**.
- router-only SFT는 accuracy를 바꾸지 않았고 상식·언어의 average p(correct)를 오히려 낮췄다. GSM8K language modeling loss 개선이 이 프로브의 판단을 개선하지 않았다.
- n=20/범주, Qwen3.5와 Qwen4의 아키텍처·크기·학습 데이터가 다르며, full 35B 대조군이 없다. "35B의 추론코어를 추출했다"는 주장의 근거로는 아직 부족하다.
- 산출물: `results/minimal_core/qwen4_35b_core_triad.json`

## 8. 다음 단계 (35B로 연결)

1. **실제 35B 추출 시도**: REAM-inspired 사용량 가중 expert merging (현재 진행), 그다음 top-32/용량 확보, router calibration과 결합.
2. **full 35B 기준선**: 40층 streaming으로 소규모 삼분류 프로브 점수를 확보해 "얼마나 잃었는가"를 직접 측정.
3. **4B layer 결과의 35B 이전**: Qwen4의 40층에도 early-block 중요성이 나타나는지 4층 블록 skip을 streaming forward로 확인. 
4. 24층 Qwen3.5 후보처럼 **shallow-core + router/​adapter 회복**을 35B에서 반복.
