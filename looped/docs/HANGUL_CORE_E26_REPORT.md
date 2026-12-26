# HANGUL-CORE E26: Z₇ 일차함수 in-context 귀납 — 현재 코어의 한계

작성일: 2026-12-26 (KST), 새 목표 Round 24

## 0. 한 줄 결과

E22·E23·E25의 “완전한 순열 예시”에서는 남은 출력 소거가 가능했다.
이번에는 그 힌트를 빼고 **Z₇의 일차함수 f(x)=(a·x+b) mod 7 (a,b=0..6, 49개)**
중 **학습 때 보지 못한 함수 12개**를 예시 2개만으로 귀납하게 했다.

작은 Transformer 코어는 **실패했다**:

- 3 seeds mean held-out function accuracy **31.39%** (30.95 / 30.61 / 32.60%)
- 우연 수준은 1/7=14.3% — 우연보다 높지만 정확한 규칙 귀납에는 크게 못 미침
- train 정확도도 52–55%에 머물러 — 일반화 이전에 train 함수족 학습 자체가 어려움
- 반면 예시 2개로 후보 49개를 열거해 a,b를 푸는 **정확한 대수적 해법은 100%**

E22~E25의 높은 성적이 “임의의 함수를 예시로 배우는 일반 추론”이 아니라
**순열·완전 예시 구조에 기댄 소거**였음을 보여주는 중요한 한계다.

## 1. 과제와 데이터

`src/hangul_core/affine_induction.py`:

- p=7. 함수족 `f(x)=(a*x+b) mod 7`, a∈0..6, b∈0..6 → 49개.
  - a=0인 상수함수 7개는 **비가역(비순열)**.
  - a≠0인 42개는 mod7 field 위 affine permutation.
- seed 20261226로 섞어 **train 37 함수 / held-out 12 함수**.
  - held-out에 상수함수 2개, 비상수 함수 10개.
- 에피소드: 서로 다른 입력 2개에 대한 정답 쌍 + 질문 상태 1개.
  - 예시 순서 2가지 × 입력쌍 C(7,2)=21 × 질문 7 = **294 에피소드/함수**
  - train **10,878** / test **3,528**; train/test 토큰 시퀀스 완전 분리.
- 토큰 시퀀스 길이 5:
  입력 0..6, 출력 7..13, 질문 14..20 → `[x1,f(x1),x2,f(x2),query]`.
- 두 입력이 있는 field에서는 `a,b`가 유일하게 결정되므로 문제는 잘 정의됨.
  정확한 후보 열거 해법은 held-out test에서 **100%**.

## 2. 모델·학습

- 같은 `InContextPermutationCore`(클래스 이름과 달리 범용 역할 토큰 Transformer):
  n_states=7, max_pos=5, d_model64, heads4, FFN128, layers2
- **69,063 파라미터**
- 2,500 steps × batch128, Adam lr1e-3, seeds0·1·2, CPU
- `src/hangul_core/e26_affine_induction_eval.py`,
  결과 `results/hangul_core/e26_affine_induction/summary.json`.

## 3. 결과

| seed | train accuracy | held-out 함수 test accuracy | 상수함수(2개) | 비상수(10개) |
|---:|---:|---:|---:|---:|
| 0 | 55.23% | 30.95% | 28.57% | 31.43% |
| 1 | 54.49% | 30.61% | 28.57% | 31.02% |
| 2 | 53.25% | 32.60% | 28.57% | 33.40% |
| mean | ~54.32% | **31.39%** | 28.57% | ~31.95% |

비교: 우연 14.29%, **정확 후보 열거 해법 100%**.
상수함수도 대부분 틀렸고, train 정확도가 55%에 머문 것은 단순한 일반화
실패가 아니라 이 small Transformer가 함수족 자체를 fitting하지 못했음을 보여준다.

## 4. 해석

- E22~E25에서 100%를 얻은 과제는 ‘입력 n−1개 → 남은 출력 하나’ 구조라
  lookup(예시에 있는 질문)과 소거(예시에 없는 질문)가 가능했다.
- E26은 입력 7개 중2개만 주고 **7개의 가능한 출력 중 정답을 함수족의
  규칙으로 계산**해야 한다. 순열 소거·예시 조회만으로는 풀 수 없다.
- 현재 Transformer는 2예시→affine 규칙이라는 관계/연산을 일반화하지 못했다.
  “추론코어 강화”는 파라미터 수만이 아니라 **과제에 맞는 귀납 편향·
  표현·학습 신호**가 필요함을 보여준다.
- 정확한 후보 열거 해법이 100%라는 점은 과제가 모호하거나 불가능해서가
  아니라, **학습된 코어의 귀납 능력이 아직 부족**하다는 것을 보여준다.
(단 이 해법은 함수족을 사람이 알고 있다고 가정한 기준선이며, 외부 지식 없이
 일반 함수를 푸는 것이 아니다.)

## 5. 한계

- Z₇ affine 함수족 하나에 한정. n=5, n=8, 다항식·다른 연산 등으로 확장하지 않았다.
- held-out 함수가 12개뿐이고, split도 한 seed. seed0의 random split을
  고정해 사용했으며 여러 split에 대한 신뢰구간은 없다.
- 정확 해법 baseline은 함수족을 아는 사람의 후보 열거이며, 코어와 같은 입력만
  받는 공정한 모델 비교라기보다 “문제가 식별 가능함”의 sanity check다.
- 2,500 steps·lr1e-3·tiny Transformer 한 설정만. 더 큰 모델·개선된 위치/관계
  표현·데이터 증강·최적화 튜닝을 하지 않았다.
- train 정확도 55%로 underfit이라는 점에서, 더 오래 학습하면 train은 오르지만
  held-out이 오를지는 이 결과만으로 알 수 없다. (탐색적 긴 학습에서 train만
  올라가고 test는 오르지 않은 관찰이 있었지만 이는 공식 seed0~2 summary에는
  포함하지 않았다.)
- E26은 부정적 결과다. “in-context affine 귀납이 불가능”이 아니라
  “현재 순열용 구조에서 학습한 이 코어는 못한다”이다.
- 한국어 표면·대화 통합·증거 게이트는 없다.

## 6. 다음 라운드

1. **귀납 편향 강화**: pairwise/관계 특징, 더 넓은 self-attention, 코드처럼
   반복 계산하는 구조, 또는 explicit 후보 집합에 대한 검증/검색.
2. 더 작은 함수족(shift/mirror)부터 점진적 커리큘럼으로 affine으로 확장.
3. **train distribution을 49개 전체**로 하고 held-out을 episode split으로
   바꿀 때 성능은? (함수 외삽 vs 예시 조합 외삽 분리)
4. 한국어 prompt로 감싸 “예시 2개로 일차 규칙을 배우는” 대화 과제로 시도.

## 7. 재현 명령

```powershell
cd C:\looped
.venv-rocm\Scripts\python.exe -m hangul_core.e26_affine_induction_eval
.venv-rocm\Scripts\python.exe -m pytest -q
```

## 8. 산출물

| 내용 | 경로 |
|---|---|
| affine 과제 데이터·정확 해법 | `src/hangul_core/affine_induction.py` |
| E26 평가·학습 | `src/hangul_core/e26_affine_induction_eval.py` |
| 결과·체크포인트 | `results/hangul_core/e26_affine_induction/summary.json`, `seed{0,1,2}.pt` |
| 테스트 | `tests/test_hangul_core_affine_induction.py` (전체 96 passed) |

