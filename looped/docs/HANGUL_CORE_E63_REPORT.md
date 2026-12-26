# HANGUL-CORE E63: 능동 판별 질문 정책의 기준선 비교

작성일: 2026-12-26 (KST), 새 목표 Round 61

## 0. 한 줄 결과

E62가 질문한 **12개 도구 시퀀스 모호 타깃**을 대상으로, 같은 질문 예산에서
능동 정책을 고정 순서·무작위 정책과 비교했다.

### E63 결과 (n=12 ambiguous targets, 질문 1회 예산 / 4회 예산)

| 정책 | 1회 질문 후 해결 | 예산4 해결 | 총 질문 수 |
|---|---:|---:|---:|
| **active**(현재) | **12 / 12** | 12 / 12 | **12** |
| fixed-order | 10 / 12 | 12 / 12 | 14 |
| random (100 seeds 평균) | **9.62 / 12** | 12.00 / 12 | 14.38 |
| random 범위 | 6–12 | 12 | 12–18 |

- 1회 예산에서 active가 fixed보다 2개, random 평균보다 2.38개 더 해결.
- 예산4에선 모두 해결되지만 active가 가장 적은 질문(12)으로 끝남.
- random도 seed에 따라 1회에 12개 모두 해결하는 경우가 있음(최대12) →
  active의 우위는 “항상 우월”이 아니라 비용·확률적 이점.

## 1. 방법

`src/hangul_core/e63_probe_policy_baseline_eval.py`
→ `results/hangul_core/e63_probe_policy_baseline/summary.json`:

- E61과 같은 74개 합성 타깃·3예시 setup에서 E61이 보류한 12개만 추림.
- 생존 도구 시퀀스 집합에 대해 각 정책이 질문할 상태 선택:
  - active: 관찰 후 가능한 질문 답 후보 bucket 제곱합 최소화
  - fixed: 미관찰·비질문 상태 최소 index
  - random: 미관찰·비질문 상태 중 무작위. seed0..99 반복.
- 관찰 뒤 생존 시퀀스의 질문 답 집합이 하나면 해결.
- 1회 질문 뒤 해결 수와 예산4 소요 질문 수 측정.

## 2. 해석

- E62의 active 질문 정책은 이 작은 모호 집합에서 1회 질문 효율이 가장 좋았다.
- 그러나 fixed/random도 4회면 전부 해결하므로 **적대적·보편적 우위는 아님**.
  질문 수가 비싸거나 기회비용이 클 때 active 이득이 중요.
- 표본12·같은 seed·같은 도메인에서 정책을 비교한 exploratory 결과이며
  held-out 검증은 아직 없다.

## 3. 한계

- 12개는 모두 질문 답 후보가 2개뿐인 경우; 답 후보가 3개 이상인 경우 미검증.
- active scoring은 탐침 위치마다 plan value를 계산하는 추가 비용이 있음;
  questions count만 비교하고 계산 call cost는 포함하지 않음.
- random 100 seeds는 seed 분산 일부만 보여줌; exact benchmark에는 fixed seed 가능.
- 전체 143 tests (이 평가는 별도 테스트 추가 없음).

## 4. 산출물

| 내용 | 경로 |
|---|---|
| E63 평가 | `src/hangul_core/e63_probe_policy_baseline_eval.py` |
| E63 결과 | `results/hangul_core/e63_probe_policy_baseline/summary.json` |

