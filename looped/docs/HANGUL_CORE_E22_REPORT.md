# HANGUL-CORE E22: 학습에 없던 순열을 예시로 귀납하는 in-context 코어

작성일: 2026-12-26 (KST), 새 목표 Round 21

## 0. 한 줄 결과

E16은 이미 학습한 다섯 연산 중에서 숨은 연산을 **선택**하는 수준이었다.
E22에서는 규칙 자체를 held-out했다.

- 상태 4개(0..3)의 순열 24개 중 **16개만 train**에 사용하고 **8개는 통째로 test**.
- 한 에피소드: 서로 다른 입력 3개의 `상태→상태` 예시 + 질문 상태 1개 →
  숨은 순열 f의 출력 `f(query)`.
- 68,420 파라미터 tiny Transformer 코어.
- 3 seeds 모두 train 100%; **held-out 순열 test 99.91%**
  (seed0 99.74%, seed1 100%, seed2 100%).
- 질문이 예시에 **없는** 상태인 경우(출력 4개 중 남은 하나를 소거해야 함):
  **99.65%** (seed0 99.0%, seed1·2 100%).
- 질문이 예시에 **나온** 상태인 경우: 100%.
- 우연 수준은 25%.

## 1. 과제와 데이터

`src/hangul_core/permutation_induction.py`:

- 순열 24개를 seed 20261226으로 섞어 train 16 / test 8로 분리.
- 각 순열마다:
  - 예시 입력 3개 고르기(4개 중 하나 생략) × 질문 4개 × 예시 순서 6가지
  - = 96 에피소드/순열 → train 1,536, test 768.
- 토큰 표현(길이 7):
  - 예시 입력: id `0..3`
  - 예시 출력: id `4..7`
  - 질문: id `8..11`
  - `[x1, f(x1), x2, f(x2), x3, f(x3), query]`
- test 순열 8개는 train 어느 에피소드에도 등장하지 않으며, train/test 토큰
  시퀀스 1,536 vs 768이 정확히 겹치지 않음을 단언.
- test 질문의 75%는 예시에 나온 상태, 25%는 나오지 않은 네 번째 상태다.
  후자는 “쓰이지 않은 출력이 정답”이라는 **전단사 소거**를 요구한다.

## 2. 모델·학습

`src/hangul_core/permutation_induction.py::InContextPermutationCore`:

- 문자/언어 embedding이 아니라 12토큰(역할 포함)을 Embedding(64)으로.
- positional embedding max7; TransformerEncoderLayer(d_model64, heads4,
  FFN128, GELU, norm_first, dropout0) × 2 layers; 마지막 위치 linear→4.
- **68,420 파라미터**.
- 1,000 steps × batch128, Adam lr1e-3, seeds0·1·2, CPU.
- `src/hangul_core/train_permutation_induction.py`.

## 3. 결과

| seed | train | **held-out 순열 test** | 질문 예시 밖(소거) | 질문 예시 안(조회) |
|---:|---:|---:|---:|---:|
| 0 | 100% | 99.74% | 98.96% | 100% |
| 1 | 100% | 100% | 100% | 100% |
| 2 | 100% | 100% | 100% | 100% |
| mean | 100% | **99.91%** | **99.65%** | 100% |

우연 수준은 25%. seed0의 오류는 768예시 중 2개, 그중 예시 밖 질문 2개였다.
held-out 순열 8개 각각의 정확도는 seed0에서도 대부분 100%이고 일부만 낮다.

## 4. 의미

- E16의 “학습한 5개 연산 중 선택”을 넘어, **학습에서 배제한 함수 자체**를
  예시에서 만들어내는 첫 결과다.
- 질문이 예시에 없는 상태여도 답을 맞힌 것은 입력→출력 세 쌍으로부터
  전단사 구조를 이용해 남은 출력을 소거한 것으로 해석될 수 있다. 이는
  코어가 새로운 규칙을 창발적으로 적용하는 능력의 작은 증거다.
- E16의 규칙 선택(알려진 후보 시뮬레이션)과 E22의 함수 귀납(후보 집합 없이
  새 순열)은 서로 다른 능력이다.

## 5. 한계 — 아직 갈 길이 많다

- **상태가 4개뿐**이다. 24개 순열 중 16개를 train·8개를 test한 작은 합성
  태스크다. 5·6 상태 일반화, 다양한 함수족(비순열·비전단사 관계)은 미검증.
- 예시 3개가 입력 4개 중3개를 직접 보여 주고 질문이 나머지 하나인 경우,
  “쓰이지 않은 출력”이라는 단순 전략으로 풀 수 있다. 모델이 그 이상의
  구조적 이론을 학습했다는 뜻은 아니다.
- 순열 구조를 아는 문제 설정이며, 예시 순서·토큰 위치·역할 표기 등 **과제
  설계의 귀납 편의**가 크다.
- 한국어·지식팩·실현기·검증기와 연결하지 않았다. 현재 E22는 추론코어
  단독 실험이고, 상태 id는 숫자 토큰이다. 한국어 prompt/answer·설명은 다음 단계.
- 노이즈 예시·모호한 예시·E18 증거 게이트와의 결합은 없다. posterior 보정,
  confidence abstention도 없다.
- 단일 아키텍처·단일 데이터 seed·3 모델 seed, 하이퍼파라미터 탐색 없음.
  우연 기준선 외의 비교 모델(단순 lookup·신경기호 알고리즘 등)도 없다.
- held-out 순열이지만 train과 같은 4개 기호 집합·같은 길이 분포다.
- 전체 테스트 91 passed(E22 테스트 2개 추가).

## 6. 다음 라운드

1. **상태 수 확장 (5~6)**과 **variable n** — 24개보다 큰 순열 공간에서의
   held-out 일반화.
2. **한국어 prompt로 감싸기**: 상태 이름·예시 문장·생각/답 템플릿 연결,
   기존 parser/realizer/verifier와 결합.
3. **노이즈·모호한 예시**에서 후보 집합/증거 게이트, “모르겠다” 정책 결합.
4. 비순열 함수족·다중 규칙, 여러 단계 적용; E16과의 차이 정량 비교.

## 7. 재현 명령

```powershell
cd C:\looped
.venv-rocm\Scripts\python.exe -m hangul_core.train_permutation_induction `
  --steps 1000 --batch-size 128 --lr 1e-3 --threads 1
.venv-rocm\Scripts\python.exe -m pytest -q
```

## 8. 산출물

| 내용 | 경로 |
|---|---|
| E22 데이터·코어 | `src/hangul_core/permutation_induction.py` |
| 학습 스크립트 | `src/hangul_core/train_permutation_induction.py` |
| 3 seeds 체크포인트·요약 | `results/hangul_core/e22_permutation_induction/seed{0,1,2}.pt`, `summary.json` |
| 테스트 | `tests/test_hangul_core_permutation_induction.py` (전체 91 passed) |

