# HANGUL-CORE E57: main 신경답 exact_task_solver 교차검증

작성일: 2026-12-26 (KST), 새 목표 Round 55

## 0. 한 줄 결과

E46·E50은 main의 “검증 실패”만 도구로 처리했다. E57은 **검증을 통과한
신경답도 exact_task_solver와 교차검증**한다. 자체 verifier의 false positive
가능성을 줄이기 위해서다.

### 전체 OOD 2,176예시 (5과제)

| task | n | internal_ok | solve | tool_answer | verified_correction | correct | tool_events |
|---|---:|---:|---:|---:|---:|---:|---:|
| color_rewrite | 192 | 192 | 192 | 0 | 0 | **192** | 192 |
| box_move | 192 | 192 | 192 | 0 | 0 | **192** | 192 |
| color_branch | 512 | 512 | 512 | 0 | 0 | **512** | 512 |
| number_mod10 | 640 | 640 | 640 | 0 | 0 | **640** | 640 |
| bracket_depth | 640 | 601 | 601 | 39 | 0 | **640** | 640 |
| **합계** | **2,176** | **2,137** | **2,137** | **39** | **0** | **2,176** | **2,176** |

- 내부 검증 통과 2,137개는 전부 exact_task_solver와 일치(교차검증
  `next_intent=solve_cross_verified`).
- 검증 실패 39개는 E50 경로로 `tool_answer`(정답39/39).
- `verified_correction`(신경답 불일치 교정)은 자연 발생 0건.
- 최종 strict correct rate **2,176/2,176 = 100%**.

## 1. 구현

### tools.py

- `ToolSelector.KINDS`에 `main_answer_verification` 추가:
  exact_task_solver, arguments(task, prompt).

### unified_dialogue.py

- `UnifiedDialogueManager(..., cross_verify_main=True)` (기본 True).
- main `turn.intent == "solve"`이면 `_verify_main_answer(original_text, turn)`:
  1. `ToolSelector.select("main_answer_verification", task, prompt)` →
     `tools.call`.
  2. 도구 결과 = 신경답 → 원래 `solve` 반환, tool event 기록
     (`next_intent="solve_cross_verified"`).
  3. 도구 결과 ≠ 신경답 → `verified_correction` 반환:
     신경답과 도구 결과를 모두 밝히고 **도구 결과를 채택**;
     `main.last_answer/last_thought/last_ok`도 교정.
  4. 도구 실패 → 신경답 유지(별도 event `solve_tool_error`).
- `verification_failed`는 기존 E50 `_tool_after_verification_failure`.
- tool_events·last_tool_call이 모든 main solve에도 기록됨(E53 trace 확장).

## 2. 검증

`src/hangul_core/e57_main_cross_verification_eval.py`
→ `results/hangul_core/e57_main_cross_verification/summary.json`:

- 위 표. totals:
  n=2176, internal_ok=2137, solve=2137, tool_answer=39,
  verified_correction=0, correct=2176, tool_events=2176.
- 자연 불일치가 없어 교정 동작은 테스트에서 확인:
  `test_main_answer_cross_verification_corrects_a_wrong_neural_answer`
  — 일부러 틀린 DialogueTurn을 넣으면 `verified_correction`,
  도구 정답 채택, main.last_answer 갱신.
- 기존 normal prompt 테스트는 이제 `u.last_tool_call == exact_task_solver`,
  `next_intent == solve_cross_verified`를 기대하도록 갱신.
- 전체 **131 passed**.

## 3. 해석

- “검증 통과”만 믿지 않고 **지식 팩 전이표 시뮬레이션과 교차검증**하는
  defense-in-depth. E46의 “verifier false positive 가능성” 한계를 런타임
  경로에서 줄임.
- 다만 실제 default OOD에서 신경답이 틀렸는데 verifier를 통과한 사례는
  없었으므로, E57의 실질적 정확도 상승은 0이고 “0 mismatch 확인”이 결과.
- 2,137개는 neural answer 그대로 + 검증 event, 39개는 tool_answer. 즉
  신경 코어가 실패한 경우만 도구가 답을 생산.
- tool trace 관점: 이제 모든 main solve가 tool event를 갖는다.

## 4. 한계

- **도구 정확성은 지식 팩 전이표에 의존**한다. 지식이 틀리면 교차검증도
  틀린다.
- 도구 오류 시 신경답을 그대로 유지하므로 도구 사용 불가 상황에서는
  false-positive 방어가 약하다.
- verified_correction 경로는 자연 발생 사례0, synthetic test로만 검증.
- 매 main solve마다 exact_task_solver가 추가 호출되어 비용·tool event 증가.
- `cross_verify_main=False`로 옵트아웃 가능하지만 CLI는 기본 True.
- 전체131 passed.

## 5. 다음 라운드

1. tool trace schema 정규화·영속화/CLI 요약.
2. 신경 confidence 기반 선택적 교차검증(비용 절감).
3. 한국어 자유 표현을 affine·D7로 확장.
4. 도구 실패·불일치 다단계 fallback 정책.

## 6. 산출물

| 내용 | 경로 |
|---|---|
| main 교차검증 | `src/hangul_core/unified_dialogue.py` |
| selector kind | `src/hangul_core/tools.py` |
| E57 평가 | `src/hangul_core/e57_main_cross_verification_eval.py` |
| E57 결과 | `results/hangul_core/e57_main_cross_verification/summary.json` |
| 테스트 | `tests/test_hangul_core_tool_protocol.py` (전체131 passed) |

