# HANGUL-CORE E30: D₇ 다중 split 안정성 감사 — 평균은 오르지만 분산이 크다

작성일: 2026-12-26 (KST), 새 목표 Round 28

## 0. 한 줄 결과

E27의 D₇ 결과(3 seeds 91.24/38.86/59.18%, 평균63.10%)가 한 split의 특별한
운인지 보기 위해, D₇ 함수14개에서 **random train10 / held-out4 split 3개**를
만들고 각 seed0–2(총 **9모델**)를 같은 1,500-step 조건으로 학습했다.

| split seed | seed0 | seed1 | seed2 | split 평균 |
|---:|---:|---:|---:|---:|
| 20261226 (E27 split) | 89.29% | 38.44% | 57.91% | 61.88% |
| 20261227 | 75.51% | 25.85% | 78.23% | 59.86% |
| 20261228 | 91.24% | 96.77% | 73.55% | **87.19%** |
| 전체 9-run | — | — | — | **mean 69.64%** |

- 전체 9-run: mean **69.64%**, run 표준편차 **22.95%p**, min 25.85%, max 96.77%.
- 우연 14.29%.
- E27 split의 3 seeds는 1500-step에서도 같은 값(89.29/38.44/57.91)으로
  재현됐다.
- 한 split이 87%까지 나오지만 다른 split은 60%대. **D₇ 부분 귀납은
  실재하는 신호지만 split·seed에 매우 민감**하다. 평균만 보고 “70% 해결”이라
  하면 안 된다.

## 1. 설계

`src/hangul_core/e30_d7_multisplit_eval.py`:

- D₇: 이동 f(x)=x+k, 반사 f(x)=k−x mod7 (14개).
- split seed 20261226·20261227·20261228:
  - `dihedral_split(p=7, train_count=10, seed=split_seed)`로 train10/test4.
  - split마다 test 함수 구성이 다르다.
- 각 split에서 model seed0·1·2:
  - `InContextPermutationCore(n_states=7, max_pos=5)` 69,063 파라미터
  - 1,500 steps, batch128, Adam lr1e-3, dropout0 (E27과 같은 구조)
- 총 9 run. 각 run train 2,940 / test 1,176 에피소드.
- test는 모델 선택에 전혀 쓰지 않았다(고정 step 1500 평가).

## 2. 결과 상세

모든 run train 정확도 100%.

| split | held-out 함수 | seed별 test accuracy |
|---|---|---:|
| 20261226 | — | 89.29 / 38.44 / 57.91 |
| 20261227 | — | 75.51 / 25.85 / 78.23 |
| 20261228 | — | 91.24 / 96.77 / 73.55 |

split 평균: 61.88 / 59.86 / 87.19%.
전체 9-run 평균69.64%, 표준편차22.95%p, 범위25.85–96.77%.

## 3. 해석 — 과추론 주의

- E27의 “평균63.1%”는 한 split·3 seed에서 나온 값이었고, 새 split 하나는
  87.2%, 다른 split은 59.9%로 크게 달라졌다.
- “D₇ 함수를 예시에서 일반화할 수 있다”는 가능성은 여러 run에서 70–97%가
  나온 것으로 보강된다. 그러나 **어떤 seed/split이 좋을지 사전에 알 수 없고,
  26%까지 떨어지는 경우도 있다**.
- 평균69.6%를 “안정적 성능”으로 부르기 어렵다. 분산(std 23%p)이 평균
  수준과 비슷하다. E29 dropout0.2도 평균을 유의미하게 올리지 못했다.
- 좋은 test 결과만 골라 보고하는 것은 test leakage다. 이 감사의 목적은
  claim을 낮추고 신뢰구간을 드러내는 데 있다.
- E26 affine(49함수)과 E28 curriculum은 여전히 부분적이다. D₇는 affine의
  쉬운 부분집합이지만 “해결”은 아니다.

## 4. 한계

- 3 split × 3 seed = 9 run만. split 간 함수가 겹칠 수 있어 독립적
  cross-validation은 아니다. 신뢰구간은 run 표준편차로만 제시.
- 1,500 steps 한 예산. E27의 2,500-step 결과(평균63.1%)와 비교하면 step에
  따른 변동도 섞여 있다. 학습 예산 곡선을 상세히 측정하지 않았다.
- **validation 함수 기반 early stopping/model selection은 아직 안 했다.**
  현재는 모든 step을 고정해 test를 한 번만 본다.
- D₇만. affine·다른 modulus·비순열 함수로 확장된 감사가 아니다.
- 탐색적으로 시도한 number/sinusoidal 상태 표상은 성능이 악화되어 채택하지
  않았다(정식 결과에는 미포함).
- 전체 테스트 99 passed (E30 전용 unit test는 아직 없음).

## 5. 다음 라운드

1. **validation 함수 기반 early stopping**으로 test leakage 없이 step/dropout을
   고를 수 있는지 검증.
2. split 수/seed 수를 늘려 신뢰구간을 정밀하게. 
3. D₇를 넘어 **affine 전체**에서의 안정성 감사(다중 split).
4. 검증을 통과한 모델만 한국어/대화/증거게이트에 연결.
5. 다른 귀납 편향: 더 큰 모델, repeat reasoning, 관계 표현 재설계.

## 6. 재현 명령

```powershell
cd C:\looped
.venv-rocm\Scripts\python.exe -m hangul_core.e30_d7_multisplit_eval
.venv-rocm\Scripts\python.exe -m pytest -q
```

## 7. 산출물

| 내용 | 경로 |
|---|---|
| E30 다중 split 평가 | `src/hangul_core/e30_d7_multisplit_eval.py` |
| E30 결과(9 runs) | `results/hangul_core/e30_d7_multisplit/summary.json` |
| E27 원 split 결과 | `results/hangul_core/e27_dihedral_induction/summary.json` |
| 전체 테스트 | 99 passed |

