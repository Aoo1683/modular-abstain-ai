# HANGUL-CORE E27: D₇ 이동·반사 함수족에서의 부분 귀납 — 아직 불안정

작성일: 2026-12-26 (KST), 새 목표 Round 25

## 0. 한 줄 결과

E26에서 Z₇ 일차함수 전체(49개)는 현재 Transformer가 거의 못 배웠다
(held-out 31.4%). 이번에는 함수족을 **D₇ = 이동 f(x)=x+k (7개) + 반사
f(x)=k−x (7개), 총14개**로 단순화해 10개 train·4개 held-out으로 학습했다.

- train 정확도는 3 seeds 모두 **100%**
- **held-out 함수** 정확도는 seed별 **91.24% / 38.86% / 59.18%**
  (평균 **63.10%**, 우연 14.29%)
- seed0은 **91.24%**로 의미 있는 부분 성공, 하지만 seed 편차가 매우 큼
- 3 seed softmax 평균 앙상블 **84.18%**, hard majority 75.51%
- 정확한 D₇ 후보열거 해법은 **100%**

“더 단순한 덧셈/반사 규칙은 현재 코어가 부분적으로 일반화할 수 있다”는
긍정적 신호와, “단일 seed로 안정적인 규칙 귀납에는 아직 못 미친다”는
한계를 동시에 보여준다.

## 1. 과제·데이터

`src/hangul_core/dihedral_induction.py`:

- p=7. 함수족:
  - 이동(rotation): `f(x)=x+k mod7`, k=0..6 (7개, a=1)
  - 반사(reflection): `f(x)=k−x mod7`, k=0..6 (7개, a=6)
- seed 20261226로 섞어 **train 10함수 / held-out 4함수**:
  - test: `(1,1)`, `(6,4)`, `(6,3)`, `(1,2)` (이동2·반사2)
  - train: 이동5·반사5
- 에피소드: 서로 다른 입력 2개의 예시 쌍(두 순서 모두) + 질문 상태 7개
  - 21×2×7 = **294 에피소드/함수**
  - train **2,940**, test **1,176**
  - train/test 토큰 시퀀스는 겹치지 않음
- 두 입력 예시로 k·이동/반사가 유일하게 식별된다.
  정확한 후보열거 해법은 test 100%.

## 2. 모델·학습

- 같은 `InContextPermutationCore`(역할 토큰 Transformer):
  n_states=7, max_pos=5, d_model64, heads4, FFN128, layers2
- **69,063 파라미터**
- 2,500 steps × batch128, Adam lr1e-3, seeds0·1·2, CPU
- `src/hangul_core/e27_dihedral_induction_eval.py`

## 3. 결과

| seed | train | held-out 함수 test | 예시에 있던 질문 | 예시에 없던 질문 | 이동 held-out | 반사 held-out |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 100% | **91.24%** | 99.11% | 88.10% | 89.97% | 92.52% |
| 1 | 100% | 38.86% | 68.45% | 27.02% | 39.46% | 38.27% |
| 2 | 100% | 59.18% | 86.90% | 48.10% | 60.88% | 57.48% |
| mean | 100% | **63.10%** | 84.82% | 54.41% | 63.44% | 62.76% |

### 3-seed 앙상블 (학습 후 저장 체크포인트로 계산)

| 방식 | 정확도 |
|---|---:|
| 개별 seed 평균 | 63.10% |
| 3 seed softmax 평균(logit ensemble) | **84.18%** |
| hard majority vote | 75.51% |

앙상블은 평균보다 낫지만 최고 seed(91.24%)보다는 낮다. 추가 모델 계산을
쓰는 방법이며, 새 seed를 훈련하거나 검증 선택을 한 것은 아니다.

## 4. 해석

- D₇는 E26 affine 전체보다 단순한 부분집합(기울기 a=±1)이고, held-out
  정확도가 31.4%→63.1%로 더 높다. **더 단순한 함수족에서는 부분적 귀납이
  가능**하다는 증거.
- 그러나 seed0만 91%이고 나머지는 39·59%로, 안정적이지 않다.
  세 seed 모두 train은 100%였으므로 일반화 실패·초기화 민감성이 크다.
- 예시 밖 질문의 정확도(평균 54.4%)가 예시 안 질문(84.8%)보다 낮다.
  “예시에 있는 것은 조회, 없는 것은 함수족 계산”의 난이도 차이를 보여준다.
- 정확 후보열거(100%)가 있으므로 과제는 식별 가능하다. 부족한 것은
  모델의 안정적인 관계/산술 귀납이다.

## 5. 한계

- **한 split(4 held-out 함수)만.** 함수 수가 적어 4개 정확도가 크게 출렁인다.
  여러 split·leave-one-out·신뢰구간은 미측정.
- seed 편차가 커서 “평균 63%”를 대표 성능으로 보기 어렵다. seed0 91%만
  선택하는 것은 test leakage이므로 best-seed 보고를 주장하지 않는다.
- 2,500 steps·동일 하이퍼파라미터·69k tiny Transformer 한 아키텍처.
- 앙상블은 사후 분석이며 test로 어떤 선택도 하지 않았지만, 실용 정책으로
  검증된 것은 아니다. 3 seed 전체 모델을 저장·평가해야 하는 비용.
- **커리큘럼 전이(D₇→affine), 다항식/다른 modulus, 다른 함수족 확장은 아직
  시도하지 않았다.** shift-only 같은 더 단순한 변형도 탐색 중에는 held-out
  일반화가 잘 되지 않았다(공식 저장 결과 아님).
- 한국어 표면·대화 통합·증거 게이트·confidence 보정 없음.
- 구현은 기능 값(예: 함수족 후보열거)을 아는 exact baseline과 비교했으며,
  모델이 실제로 “덧셈 알고리즘”을 구현했는지 분석하지 않았다.
- 전체 테스트 98 passed (E27 테스트 2개 추가).

## 6. 다음 라운드

1. **여러 split/leave-one-function-out**으로 D₇ 일반화의 신뢰구간 측정.
2. **귀납 편향 강화**: 관계 특징(pairwise difference), 더 큰 model,
   repeat/loop 추론, dropout/regularization으로 seed 편차 줄이기.
3. **커리큘럼 전이**: D₇ → affine 전체로 fine-tune하면 E26 31%가 오르는가.
4. 안정화되면 한국어 표면·대화에 연결.

## 7. 재현 명령

```powershell
cd C:\looped
.venv-rocm\Scripts\python.exe -m hangul_core.e27_dihedral_induction_eval
.venv-rocm\Scripts\python.exe -m pytest -q
```

## 8. 산출물

| 내용 | 경로 |
|---|---|
| D₇ 함수족·정확 해법 | `src/hangul_core/dihedral_induction.py` |
| E27 평가·학습 | `src/hangul_core/e27_dihedral_induction_eval.py` |
| 3-seed 결과·체크포인트 | `results/hangul_core/e27_dihedral_induction/summary.json`, `seed{0,1,2}.pt` |
| 앙상블 분석 | `results/hangul_core/e27_dihedral_induction/ensemble.json` |
| 테스트 | `tests/test_hangul_core_dihedral_induction.py` (전체 98 passed) |

