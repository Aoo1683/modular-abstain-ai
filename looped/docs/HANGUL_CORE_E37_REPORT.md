# HANGUL-CORE E37: seed 합의 게이트 — 불일치를 불확실성으로 사용

작성일: 2026-12-26 (KST), 새 목표 Round 35

## 0. 한 줄 결과

E27·E30에서 seed 편차가 컸다. 이번 E37은 이를 버그로만 보지 않고
**seed들이 합의하는 정도를 불확실성 신호로** 사용했다. E27 D₇의 저장된
3 seed 체크포인트를 그대로 사용(재학습 없음).

D₇ 단일 split test 1,176예시:

| gate | 답한 비율(coverage) | 답한 경우 정확도 |
|---|---:|---:|
| 모든 예시에 majority 답 | 100% | 75.51% |
| **2개 이상 seed 동의** | **74.23%** (873/1,176) | **91.29%** |
| **3개 모두 동의** | **26.28%** (309/1,176) | **98.06%** |
| 3개가 모두 다름 → 보류 | 보류 25.77% | (그들의 majority 정확도 30.03%) |

- softmax 확률 평균 앙상블 정확도는 84.18%.
- “2개 이상 동의”만 답하면 74%를 답하면서 정확도91.29%를 얻어, 모든 예시에
  답하는 majority(75.51%)·softmax ensemble(84.18%)보다 위험을 줄인다.
- “3개 모두 동의”는 26%만 답하지만 98.06% 정확도로 가장 보수적.
- 세 seed 모두 다른 303예시(25.77%)는 majority 정확도가 30.03%로 낮아
  **보류가 합리적**이다.
- n=5(14,400)·n=6(4,320)의 3 seed는 모두 개별 정확도 100%였다 →
  동의 게이트도 coverage 100%, accuracy 100%. 이 두 과제에서는 gate가
  비용만 늘고 이득은 없다.

## 1. 구현·실험

### `ensemble_gate.py`

- 입력: `[n_models, n_examples]` 예측 tensor, 선택적 정답.
- 예시별 최대 동의 수(agree_count), majority 예측(`torch.mode`).
- threshold k=1..n_models별 accepted 수·coverage·accepted accuracy.
- 모든 seed 불일치 그룹과 개별 seed 정확도도 요약.

### `e37_agreement_gate_eval.py`

- D7: E27 `dihedral_induction/seed{0,1,2}.pt`, E27 test 1,176예시.
- 비교: individual 평균·softmax 평균·majority.
- n5: E23 seed0–2, E23 test 14,400.
- n6: E25 seed0–2, E25 test 4,320.
- 평가는 모두 held-out test 사후 분석이며 threshold 선택/튜닝에 test를 쓰지 않음
  — 다만 보고서에서 사례를 고른 것은 post-hoc임을 명시.

## 2. 결과 상세 (D₇)

| seed / 방식 | 정확도 |
|---|---:|
| seed0 | 91.24% |
| seed1 | 38.86% |
| seed2 | 59.18% |
| individual 평균 | 63.10% |
| hard majority(전체) | 75.51% |
| softmax 평균 앙상블 | 84.18% |
| **2/3 이상 동의만 답** | **91.29% · coverage74.23%** |
| **3/3 동의만 답** | **98.06% · coverage26.28%** |
| 3/3 모두 불일치 | 25.77% 표본, majority 정확도30.03% → 보류 |

## 3. 해석 — 과추론 주의와 추론 확장

- “동의가 강할수록 맞을 가능성이 높다”는 신호가 이론적으로 그럴듯할 뿐 아니라
  이 toy 실험에서 실제로 나타났다. 불확실한 seed 불일치를 답으로 강행하지
  않고 보류하는 것은 “과추론 주의”에 맞다.
- 동시에, 세 seed를 돌리는 것은 **추론에 더 많은 계산/모델을 쓰는 확장**이다.
  E20/E27 식의 “필요하면 추론을 늘린다”와도 연결된다.
- 그러나 **모든 seed가 동의해도 1.94%는 틀린다.** 합의는 확률 보장이 아니라
  heuristic confidence다. “3/3 합의 = 정답”이 아니다.
- E27의 3 seed는 같은 split에서 학습했고, seed1·2가 저성능이어도 2/3
  agreement가 잘 작동한 것은 흥미롭지만 seed 셋만 사용한 불안정한 추정이다.

## 4. 한계

- E27 단일 split·seed 3개만. 다른 split·더 많은 seed·독립 검증 표본에서의
  coverage/accuracy 곡선이 없다.
- threshold k=2/3을 사후 예시로 선택; **validation으로 gate threshold를
  선택하지 않았고** test 성능을 보고 구성을 정했다. 이 수치는 탐색적이다.
- n5/n6는 세 seed 모두100%여서 gate가 전부 수용 → 이득 없음. 이 과제들에
  대해서는 실질적인 confidence 신호가 아니다.
- seed 앙상블은 모델 3개 inference 비용. 3 seed가 독립적 다양성을 보장하지
  않고 초기화만 다르다. 더 많은 seed·다른 데이터 순서·다른 모델군 ensemble은
  미시험.
- 합의가 100% 일치해도 오류가 1.94% 존재; softmax 확률 보정(ECE)이나
  out-of-distribution 탐지는 없다.
- D₇는 한국어 대화 표면에 연결돼 있지 않다. E31/E34 한국어 대화는 seed0만
  사용한다.
- E37 게이트는 테스트 예측을 사후 분류한 결과이지 실제 시스템 runtime에
  통합하지 않았다.
- 테스트 1개 추가 → 전체 109 passed.

## 5. 다음 라운드

1. **여러 seed ensemble을 실제 대화/추론 표면에 연결**: n5/n6 seed ensemble은
   모두100%이므로 비용 대비 이득 없지만, D7/affine에는 gate 적용 실험 가능.
2. validation으로 threshold/gate 정책 선택, 다중 split로 gate 곡선 검증.
3. E35 라우터에서 모호한 입력 처리·한국어 표현 변형.
4. affine 전체에 대한 다중 seed ensemble/agreement.

## 6. 재현 명령

```powershell
cd C:\looped
.venv-rocm\Scripts\python.exe -m hangul_core.e37_agreement_gate_eval
.venv-rocm\Scripts\python.exe -m pytest -q
```

## 7. 산출물

| 내용 | 경로 |
|---|---|
| 합의 게이트 helper | `src/hangul_core/ensemble_gate.py` |
| E37 평가 | `src/hangul_core/e37_agreement_gate_eval.py` |
| E37 결과 | `results/hangul_core/e37_agreement_gate/summary.json` |
| 테스트 | `tests/test_hangul_core_ensemble_gate.py` (전체 109 passed) |

