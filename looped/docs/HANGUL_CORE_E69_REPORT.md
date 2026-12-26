# HANGUL-CORE E69: 정보 도구 자기문답을 Unified 루프와 정식 통합

작성일: 2026-12-26 (KST), 새 목표 Round 66

## 0. 한 줄 결과

E68의 양성 사례(검증 실패 → exact_task_solver)를 이제
`BudgetedSelfQuestioningLoop` 경로로 직접 통합했다.

- main `verification_failed` → `MethodOutcome(exact_task_solver, decided)`
  → `BudgetedSelfQuestioningLoop(max_steps=1)` → `solved`
- `u.last_self_question`으로 판정·시도·종료 이유 확인 가능
- OOD 2,176: solve2,137, tool_answer39, **loop_solved39/39**,
  correct39, 1-step39, method39, singleton_union39

## 1. 구현

### unified_dialogue.py

- `self.last_self_question = None` 추가(초기화·handle 시작마다 reset).
- `_tool_after_verification_failure`:
  - `exact_task_solver` 결과를
    `MethodOutcome("exact_task_solver", "decided", (result.output,), calls=1)`
    로 감쌈(실패면 inconsistent).
  - `BudgetedSelfQuestioningLoop([("exact_task_solver", closure)], max_steps=1)`
    실행 → `self.last_self_question`.
  - `.status == "solved"`이면 `tool_answer`; 아니면 기존 `tool_failed`.
  - 응답 문구: “스스로 하위 질문을 만들어 외부 도구 … 호출”로 변경
    (“모르겠습니다”와 “외부 도구” substring 유지).
- E68의 ToolCall/tool_events 내용은 그대로 보존.

### self_questioning.py

- `MethodOutcome.answer_candidates`/`SelfQuestioningResult.answer` 타입을
  임의 답(문자열 가능)으로 일반화(annotation만 object로 변경).
- E66/E67의 int 답 사용 및 테스트는 그대로 유효.

## 2. 검증

`src/hangul_core/e69_self_questioning_integration_eval.py`
→ `results/hangul_core/e69_self_questioning_integration/summary.json`:

- n=2176, stats:
  solve2137, tool_answer39, loop_solved39, correct39, one_step39,
  exact_solver_method39, singleton_termination39.
- elapsed_seconds 1.6039 (E68과 같은 전체 OOD 처리 측정, cross-verify 호출 포함).
- `tests/test_hangul_core_tool_protocol.py`의 기존 실패 케이스에
  `last_self_question` status/answer/attempt/method/termination 검증 추가.
- 전체 **146 passed**.

## 3. 해석

- 이제 “정보 있는 도구 자기문답”이 별도 실험이 아니라 **Unified 런타임의
  실제 판정 경로**다. 사용자 질문 대신 내부 1-step 자기문답 → 도구 결과.
- E66/E67의 음성 결과와 비교해, 같은 `BudgetedSelfQuestioningLoop`이어도
  method가 정보 있는 도구이면 질문0·정답을 냄을 런타임에서 확인.
- last_self_question은 termination reason·attempt 목록을 남겨 추적 가능.

## 4. 한계

- 이 통합은 main `verification_failed` 경로에 한정; other ambiguous dialogue
  paths는 여전히 사용자 probe 또는 abstain.
- loop max_steps=1 고정; exact_task_solver 외 다른 정보 도구의 순차 시도 없음.
- exact_task_solver가 실패하면 tool_failed answerNone (대안 질문 없음).
- E69 elapsed1.60초는 E68과 동일한 전체 OOD 측정이며 실패39 latency만의 값이
  아니다.
- E66/E67에서의 부정적 결과(정보없는 자기문답은 이득 없음)는 그대로.
- 신규 test function 없음(기존 test에 assertion 추가) → 전체146 tests.

## 5. 산출물

| 내용 | 경로 |
|---|---|
| 자기문답 통합 | `src/hangul_core/unified_dialogue.py` (`last_self_question`) |
| E69 평가 | `src/hangul_core/e69_self_questioning_integration_eval.py` |
| E69 결과 | `results/hangul_core/e69_self_questioning_integration/summary.json` |
| 테스트 | `tests/test_hangul_core_tool_protocol.py` (전체146 passed) |

