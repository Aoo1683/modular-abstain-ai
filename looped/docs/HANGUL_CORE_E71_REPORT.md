# HANGUL-CORE E71: 정보도구 고장 시 자기문답 fail-closed 검증

작성일: 2026-12-26 (KST), 새 목표 Round 68

## 0. 한 줄 결과

E69/E70의 정보도구 자기문답이 도구 장애 시에도 “모를 때 답하지 않는다”를
지키는지 검증했다. 자연 검증실패 39건에서 `exact_task_solver`가 고장 나도록
시뮬레이션한 결과:

- `tool_failed` **39 / 39**
- `answer=None` **39 / 39**
- 오답 **0**
- `last_self_question.status = needs_probe` 39
- termination `no_surviving_hypotheses` 39
- attempts=1, attempt.status=inconsistent 39
- tool_failed event 39
- 복구 후 첫 실패 prompt 재시도 → `tool_answer`, 정답

## 1. 방법

`src/hangul_core/e71_self_questioning_fail_closed_eval.py`:

- UnifiedDialogueManager 로드.
- main raw `system.answer(prompt).ok == False`인 OOD prompt 39개 수집
  (bracket_depth).
- `u.tools._tools["exact_task_solver"]` handler를
  `ToolResult(False, error="simulated exact_task_solver outage")`로 일시 교체.
- 39 prompt를 `u.handle`에 넣어 intent/answer/last_self_question/tool_events 확인.
- handler 복구 후 하나 재시도.

### 결과

| 항목 | 수 |
|---|---:|
| 자연 검증실패 prompt | 39 |
| tool_failed | **39** |
| answer_none | **39** |
| wrong_answer | **0** |
| sq_needs_probe | 39 |
| term_no_surviving_hypotheses | 39 |
| sq_attempts_1 | 39 |
| tool_failed_event | 39 |
| 복구 후 intent | tool_answer |
| 복구 후 correct | True |

## 2. 해석

- 정보도구가 실패하면 loop의 `possible` 합집합이 비어
  `needs_probe`·`no_surviving_hypotheses`로 종료한다.
- Unified는 `tool_answer`를 만들지 않고 `tool_failed`·answer=None·
  “지금은 모르겠습니다”를 유지한다. → **fail-closed**.
- 도구 복구 후 같은 prompt는 정상 tool_answer로 돌아온다.
- “모를 때 모른다고” 정책이 성공 경로만이 아니라 실패 경로에서도 유지됨.

## 3. 한계

- 고장은 handler 교체로 만든 **합성 장애**; 실제 네트워크/예외/timeout과
  세부적으로 다를 수 있음.
- 이 경로는 tool_failed 후 대안 질문/probe를 사용자에게 제시하지 않고 바로
  answer=None 보류. “probe 제안”까지는 미구현.
- 복구 후 재시도는1 prompt만 확인(나머지38도 handler 복구된 상태에서
  동일하게 동작할 것으로 보지만 미검증).
- tool_events에는 failure event가 남지만, 별도의 장애 원인 taxonomy/retry
  budget 정책은 없음.
- 새 테스트1개 추가 → 전체 **148 passed**.

## 4. 산출물

| 내용 | 경로 |
|---|---|
| E71 평가 | `src/hangul_core/e71_self_questioning_fail_closed_eval.py` |
| E71 결과 | `results/hangul_core/e71_self_questioning_fail_closed/summary.json` |
| 테스트 추가 | `tests/test_hangul_core_tool_protocol.py` (전체148 passed) |

