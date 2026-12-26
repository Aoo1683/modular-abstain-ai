# HANGUL-CORE E29: 드롭아웃 정규화 — D₇ seed 불안정성은 줄지 않았다

작성일: 2026-12-26 (KST), 새 목표 Round 27

## 0. 한 줄 결과

E27 D₇에서 seed 편차가 컸기 때문에(91.24 / 38.86 / 59.18%, 평균63.10%)
Transformer encoder에 **dropout 0.2**를 넣어 같은 조건(2,500 steps,
seeds0–2)으로 다시 학습했다.

| seed | E27 no dropout | E29 dropout0.2 | 차이 |
|---:|---:|---:|---:|
| 0 | 91.24% | 72.87% | -18.38%p |
| 1 | 38.86% | 33.84% | -5.02%p |
| 2 | 59.18% | 86.48% | +27.30%p |
| **mean** | **63.10%** | **64.40%** | **+1.31%p** |

- seed2는 크게 올랐지만 seed0이 크게 내려갔다.
- 평균 +1.31%p는 seed 3개·한 split의 변동을 고려하면 유의미한 개선이라
  보기 어렵다. **드롭아웃만으로는 seed 불안정성이 해소되지 않았다.**
- train 정확도는 3 seeds 모두 100%로 남아, 여전히 training function에
  과적합하는 경향이 있다.

## 1. 구현

- `src/hangul_core/permutation_induction.py::InContextPermutationCore`에
  선택 인자 `dropout: float = 0.0`을 추가해 TransformerEncoderLayer에 전달.
- checkpoint config에 dropout을 저장하고 `load`에서 `cfg.get("dropout",0.0)`로
  읽어 기존 E22~E28 체크포인트와 호환 유지.
- E29는 `dihedral_split(p=7, train_count=10)`와 E27과 같은 train 2,940 /
  test 1,176 에피소드, 같은 69,063 파라미터, Adam lr1e-3, 2,500 steps.
- `src/hangul_core/e29_dropout_dihedral_eval.py`,
  결과 `results/hangul_core/e29_dropout_dihedral/summary.json`.

## 2. 상세 결과

| seed | train | held-out test | 이동 held-out | 반사 held-out |
|---:|---:|---:|---:|---:|
| 0 | 100% | 72.87% | 72.96% | 72.79% |
| 1 | 100% | 33.84% | 33.50% | 34.18% |
| 2 | 100% | 86.48% | 86.05% | 86.90% |

학습 중 평가(500-step 간격):

| seed | 500 | 1,000 | 1,500 | 2,000 | 2,500 |
|---:|---:|---:|---:|---:|---:|
| 0 | 14.71% | 70.24% | 72.19% | 72.96% | 72.87% |
| 1 | 7.14% | 32.40% | 33.67% | 33.67% | 33.84% |
| 2 | 24.66% | 81.04% | 84.10% | 85.03% | 86.48% |

- seed2는 완만하게 상승, seed0은 1,000–1,500 이후 정체, seed1은 낮게 정체.
- 탐색 단계에서 1,500 step 드롭아웃이 높아 보였던 관찰은 고정 seed·고정
  실행에서 재현되지 않았다. **탐색 결과를 성능 주장에 사용하지 않는다.**
  단일 test 결과로 learning-step을 고르는 것은 test leakage이므로 금지.

## 3. 해석

- Dropout은 이 작은 데이터에서 seed별 궤적을 바꾸지만 해결책은 아니다.
  E27과 E29 모두 train 100% → held-out은 seed에 따라 34~86%.
  3 seed 평균은 비슷하지만 분산이 여전히 크다.
- 진짜 원인은 “training function만 외워도 train loss 0”이 되는 문제와
  held-out 함수족 외삽의 어려움이다. 단순 정규화 한 가지로는 부족하다.
- 학습 중간 checkpoint를 **별도 validation 함수**에서 선택하는 조기 종료,
  여러 split, 더 구조적인 귀납 편향이 필요하다.

## 4. 한계

- D₇ 한 split·3 seeds·2,500 steps·dropout 0.2 한 값만. dropout 0.05/0.1,
  weight decay, label smoothing, layer별 dropout은 정식 비교하지 않았다.
- test 4함수(1,176예시)뿐이라 seed·함수 변동이 큼.
- validation split/early stopping 없음. test로 hyperparameter를 고르지 않았다.
- E29 결과는 E27에 대한 재현이지만, E28 affine curriculum으로의 전이는 시험하지 않았다.
- 한국어/대화/증거 게이트와 무관한 abstract-id toy 실험.
- 전체 테스트 99 passed (dropout config roundtrip 테스트 1개 추가).

## 5. 다음 라운드

1. **validation 함수 기반 early stopping** — test를 보지 않고 step/dropout 선택.
2. **여러 split/LOO**로 seed×함수 변동 신뢰구간 측정.
3. 관계 특징(pairwise diff/sum)은 탐색 시 오히려 악화됐음 → 특징을
   **embedding concat/bilinear relation**으로 넣는 등 표현 방식 재설계.
4. 더 큰 모델/더 긴 학습의 underfitting·overfitting 경계 체크.
5. 작은 성공(순열 n=4~6, 한국어 wrapper)을 대화/CLI에 연결해 실제 응답 흐름 완성.

## 6. 재현 명령

```powershell
cd C:\looped
.venv-rocm\Scripts\python.exe -m hangul_core.e29_dropout_dihedral_eval
.venv-rocm\Scripts\python.exe -m pytest -q
```

## 7. 산출물

| 내용 | 경로 |
|---|---|
| E29 평가 | `src/hangul_core/e29_dropout_dihedral_eval.py` |
| E29 요약·체크포인트 | `results/hangul_core/e29_dropout_dihedral/summary.json`, `seed{0,1,2}.pt` |
| dropout 지원 코어 | `src/hangul_core/permutation_induction.py` |
| dropout roundtrip 테스트 | `tests/test_hangul_core_dihedral_induction.py` (전체 99 passed) |

