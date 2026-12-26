# HANGUL-CORE E66: 예산 제한 자기문답 루프 — 질문 감소 기준 기각

작성일: 2026-12-26 (KST), 새 목표 Round 63

## 0. 한 줄 결과

E61에서 사용자 질문이 필요했던 모호 타깃 12개에 **예산3 자기문답 루프**를
시험했다: ①기본 도구시퀀스 → ②원자 프로그램 가설 → ③발명 도구 확장
시퀀스. 결과는 **내부 해결 0/12**, 사용자 질문 **12→12(감소 없음)**,
추가 호출 비용만 증가 → **질문 감소 기법으로 기각**.

### E66 결과 (E61 ambiguous 12 targets)

| 항목 | 자기문답 루프 | 즉시 질문 기준선 |
|---|---:|---:|
| 내부 해결 (질문 전) | **0 / 12** | 0 / 12 |
| needs_probe | 12 | — |
| 사용자 질문 필요 | **12** | **12** |
| 1회 probe 후 정답 | (질문 후 기준선과 동일한 probe 가정) | **12 / 12** |
| mean steps | 3.0 | 1(초기 도구탐색) |
| termination | budget_exhausted 12 | — |
| union answer candidates 평균 | 5.4167 | — |
| loop 자체 오답(내부 solved) | 0 | — |

### 비용 / 위험

- method attempts: base 12 + atomic 12 + promoted expanded 12 = 36 회
  (기준선 초기 도구탐색 1회당 대비 추가 24회).
- call units:
  - base_tool_sequence 1,769 (기준선 초기 도구탐색과 동일 값)
  - atomic_program 22,800 (**가설 screening 1,900×12**; 도구 호출과 다른 단위)
  - promoted_catalog_tool_sequence 1,153
  - baseline initial tool call units 1,769.
- **대안 확장 catalog를 “유일답”이라고 믿었다면** 9개에서 답을 냈지만
  **4정답·5오답**. 보수적 union 규칙이 없으면 위험. 따라서 이 답들을 채택하지 않음.

## 1. 구현 — self_questioning.py

- `MethodOutcome(method, status, answer_candidates, calls, detail)`.
- `SelfQuestioningResult(status, answer, answer_candidates, attempts, termination)`.
- `BudgetedSelfQuestioningLoop(methods, max_steps=3)`:
  - 순서대로 method 실행; 각 method 결과(decided/ambiguous/inconsistent)를
    `possible` 합집합에 반영.
  - `possible`이 singleton이고 method가 생존 후보를 가질 때만 solved.
    기존에는 처음부터 base가2후보 → union은 계속 ≥2.
  - 동일 state signature 반복 → `duplicate_state` 종료.
  - `max_steps` 도달 → `budget_exhausted` 종료.
  - 그 외 `needs_probe`, answer=None.
- 평가 methods:
  1. `base_tool_sequence`: E61 5도구 깊이≤3 (memo)
  2. `atomic_program`: 1,900 원자 프로그램 consistent
  3. `promoted_catalog_tool_sequence`: E64 발명3도구 포함 깊이2

## 2. 평가

`src/hangul_core/e66_self_questioning_eval.py`
→ `results/hangul_core/e66_self_questioning/summary.json`:

- n=12 (E61 ambiguous set)
- loop status_counts `needs_probe=12`, termination `budget_exhausted=12`,
  mean_steps3.0, mean_union_size5.4167, solved_before_user_question0.
- `naive_unique_method_answer_audit`:
  `promoted_catalog_tool_sequence` correct4 wrong5.
- immediate baseline: questions12, success_after_one_probe12.
- 새 테스트2개:
  - max_steps 제한·union divergence에서 answer하지 않음
  - duplicate state 종료, singleton union이면 solved
- 전체 **146 passed**.

## 3. 판정 — 기각

- 질문 감소 기준: **감소 없음(12→12)** 이므로 이 벤치마크에서 자기문답 루프는
  **기각**. 원인: 세 방법이 같은 3예시를 볼 뿐 **새 관찰을 만들지 않는다**.
  도구/가설 공간을 넓히면 오히려 후보 답 집합이 커진다.
- 오답률이 악화되지는 않았지만(내부 확정 없음) 비용·단계가 증가.
- strict union은 무모한 대안 답 채택을 막았지만 질문 필요 여부를 줄이지 못함.
- 다음 가설: 자기문답은 “같은 증거를 다른 코드로 다시 계산”하는 게 아니라,
  **새 정보를 주는 도구 호출 또는 하위 관찰**을 만들어야 질문을 줄일 수 있다.

## 4. 한계

- 12개 E61 ambiguous 사례만; 다른 문제·더 큰 조합공간·성공 사례 미검증.
- method union은 보수적이지만 확률 가중이나 공식 모델통합은 아니다.
- immediate baseline의 “질문 후 12/12”는 E62 active probe와 같은 1회
  관찰 시나리오에 근거하며, E66에서 질문 후 union 재검증은 하지 않았다.
- 방법별 `call_units`는 이질적(원자 1,900 가설검사 vs 툴 memo 호출);
  단일 비용 단위가 아니다. latency wall-clock은 따로 측정하지 않았다.
- 루프는 아직 Unified 대화·live CUI에 연결하지 않은 offline 실험.
- 전체146 tests.

## 5. 산출물

| 내용 | 경로 |
|---|---|
| 예산제한 자기문답 루프 | `src/hangul_core/self_questioning.py` |
| E66 평가 | `src/hangul_core/e66_self_questioning_eval.py` |
| E66 결과 | `results/hangul_core/e66_self_questioning/summary.json` |
| 테스트 | `tests/test_hangul_core_self_questioning.py` (전체146 passed) |

