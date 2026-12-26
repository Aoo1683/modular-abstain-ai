# HANGUL-CORE E25: 6상태 미학습 순열 귀납

작성일: 2026-12-26 (KST), 새 목표 Round 23

## 0. 한 줄 결과

E22·E23의 순열 in-context 귀납을 **6상태(6!=720개 순열)** 로 확장했다.
720개 중 600개 train·120개 held-out, 예시 5쌍+질문.

- 3 seeds 모두 **held-out 순열 test 100%**
- 4,320 test에피소드/seed, 예시에 없는 질문(6개 중 남은 상태 소거) 720개도 100%
- 69,190 파라미터 Transformer 코어
- 우연 수준 16.7%

## 1. 과제·데이터

- 상태 6개(0..5), 순열 720개.
- seed 20261226으로 섞어 **train 600개 / test 120개**. test 순열은 train에
  전혀 등장하지 않는다.
- 예시 5쌍(입력 6개 중 하나 생략) + 질문 상태 → 숨은 순열의 출력.
- full order 경우의 수(순열당 6×6×5! = 4,320)는 너무 커서,
  **각 (생략 입력, 질문) 조합마다 예시 순서 1개를 샘플링**:
  - 순열당 36 episodes → train 21,600, test 4,320
  - test 질문의 5/6은 예시 입력, 1/6은 예시에 없는 입력(소거 추론)
- `build_sampled_permutation_episodes`가 seed 기반으로 순서를 샘플링.
  train/test 토큰 시퀀스가 겹치지 않음을 단언.
- 시퀀스 길이 11 (입력 5쌍 + 질문), 역할별 토큰:
  입력 0–5, 출력 6–11, 질문 12–17.

## 2. 모델·학습

- 같은 `InContextPermutationCore`, `n_states=6`, `max_pos=11`
- **69,190 파라미터**, Transformer2층 d_model64 heads4 FFN128
- 1,500 steps × batch128, Adam lr1e-3, seeds0·1·2, CPU
- E22/E23의 기본 full-order builder를 확장한 sampling 옵션 사용

## 3. 결과

| seed | train | **held-out 순열 test** | 예시 안 질문 | 예시 밖 질문 |
|---:|---:|---:|---:|---:|
| 0 | 100% | **100%** | 100% | 100% |
| 1 | 100% | **100%** | 100% | 100% |
| 2 | 100% | **100%** | 100% | 100% |

우연 16.7%. 5상태(E23) 100%가 6상태에서도 유지됐다.

## 4. 해석

- 함수 공간이 120→720개로 6배 커져도 같은 아키텍처가 학습한 순열 밖
  held-out 순열을 모두 맞혔다. in-context 귀납이 5상태의 우연한 결과가
  아니라는 추가 근거다.
- 다만 예시가 “입력 6개 중 5개”를 직접 제공하므로, 예시에 없는 질문은
  쓰이지 않은 출력을 고르는 소거 전략으로 풀 수 있다. 그 구조 자체가
  문제 설계의 큰 힌트다.
- 6상태의 한국어 표면 wrapper(E24는 5상태까지)와 대화 연결은 아직 없다.

## 5. 한계

- 순열 함수족·완전한 예시(5/6 입력) 조건만. 비순열 함수·함수족 혼합·
  예시 누락/노이즈·충돌은 미시험.
- 에피소드 순서를 조합당 1개만 샘플링했다. E23은 모든 순서를 사용했고
  E25는 훨씬 적은 데이터(순열당 36 vs 600)로도 100%를 얻었지만, 순서
  일반화가 학습된 것인지 시험하지 않았다(다른 순서 test 미평가).
- `n_states=7` 이상, variable n, 더 적은 train permutation으로의 sample
  efficiency 곡선은 미시험.
- 3 seeds, 한 데이터 seed, 한 아키텍처. 다른 단순한 기호 알고리즘과의
  비교·이론적 이유 분석은 없다.
- 문항이 한국어가 아니라 추상 id(0..5) 토큰이다. E24 n=5 wrapper를
  n=6용으로 확장하지 않았다.
- 정답을 확신하지 못할 때의 증거 게이트/후보 집합·confidence calibration
  미구현. 모두 100%여서 이번 test에서는 보류가 발생하지 않는다.

## 6. 다음 라운드

1. **비순열 함수족**과 **불완전·노이즈 예시**에서의 귀납·보류 정책.
2. 6상태 한국어 wrapper 확장, 자유 표현 변형.
3. n=7·variable n·train permutation 수 sample-efficiency sweep.
4. 이 규칙 귀납 코어를 대화/CLI에 통합해 “예시로 규칙을 배워 적용하는 대화”로.

## 7. 재현 명령

```powershell
cd C:\looped
.venv-rocm\Scripts\python.exe -m hangul_core.train_permutation_induction `
  --n-states 6 --train-count 600 --orders-per-pair 1 `
  --steps 1500 --batch-size 128 --lr 1e-3 --threads 1 `
  --out-dir results\hangul_core\e25_permutation_induction_n6
.venv-rocm\Scripts\python.exe -m pytest -q
```

## 8. 산출물

| 내용 | 경로 |
|---|---|
| E25 체크포인트·요약 | `results/hangul_core/e25_permutation_induction_n6/seed{0,1,2}.pt`, `summary.json` |
| 샘플링 episode builder | `src/hangul_core/permutation_induction.py` (`build_sampled_permutation_episodes`) |
| 학습 옵션 | `src/hangul_core/train_permutation_induction.py --n-states 6 --orders-per-pair 1` |
| 테스트 | `tests/test_hangul_core_permutation_induction.py`의 n=6 테스트 추가 (전체 94 passed) |

