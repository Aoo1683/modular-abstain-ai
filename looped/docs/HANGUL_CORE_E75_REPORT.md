# HANGUL-CORE E75: tool_failed 후 대안 probe·복구 경로·“다시 시도”

작성일: 2026-12-26 (KST), 새 목표 Round 72

## 0. 한 줄 결과

새 지침 1번 후반: “도구가 고장 나 tool_failed한 경우 억지로 재계산하거나
침묵으로 끝내지 말고 다음으로 확인해야 할 대안 질문(probe)이나 복구 경로를
제시하라”

E71은 answer=None까지만 했고 아무 안내가 없었다. E75는:

- 실패 응답에 **대안 질문(probe)** + **복구 경로 3개**를 명시
- 원문/task/error를 `pending_recovery`·`last_recovery`에 저장
- “다시 시도”/“재시도”/“retry” 입력 시 원래 prompt로 exact_task_solver 재호출
- 성공 시 pending_recovery 삭제

### E75 결과 (자연 검증실패 39건, 도구 outage 시뮬레이션)

| 항목 | 결과 |
|---|---:|
| tool_failed | 39 / 39 |
| answer=None | 39 / 39 |
| 응답에 대안 질문(probe) 포함 | **39 / 39** |
| 응답에 복구 경로 포함 | **39 / 39** |
| pending_recovery 저장 | 39 / 39 |
| recovery probe 비어있지 않음 | 39 / 39 |
| 복구 경로 3개 이상 | 39 / 39 |
| 도구 복구 후 “다시 시도”→tool_answer | **39 / 39** |
| 다시 시도 정답 | **39 / 39** |
| retry 후 pending_recovery 해제 | 39 / 39 |

## 1. 설계

### 실패 응답의 대안 질문 예

> 대안 질문(probe): 원문의 시작 상태·연산 순서·질문이 정확한가요? (괄호 깊이 문제)
> 일부가 빠지거나 잘못 들어갔다면 원문을 고쳐 다시 보내 주세요.
> 시작 깊이와 여는/닫는 괄호 개수를 확인해 주세요.

### 복구 경로

1. 같은 문제를 다시 보내거나 “다시 시도”라고 말하면 `exact_task_solver` 재호출
2. 원문 수정 후 다시 보내기 (시작 상태·규칙 순서·질문)
3. “초기화” 후 다른 문제로

### 구현

- `UnifiedDialogueManager._recovery_plan(task, original_text, error)`:
  task별 한국어 설명 + probe + paths + error + text.
- `_tool_after_verification_failure` 실패 branch:
  reply에 `대안 질문(probe): ...` / `복구 경로: ...` 추가,
  `last_recovery`·`pending_recovery` 저장.
- `_retry_recovery()`:
  pending_recovery의 원문/ task로 verification_failed turn 재구성 →
  `_tool_after_verification_failure` 재호출.
- `handle`: pending_recovery가 있고 “다시 시도/재시도/retry”면 retry branch.
  다른 새 메시지가 오면 pending_recovery는 폐기(대화가 전진).
- 성공 시 pending_recovery·last_recovery clear; `_reset_both`도 clear.

## 2. 검증

`src/hangul_core/e75_tool_failed_recovery_eval.py`
→ `results/hangul_core/e75_tool_failed_recovery/summary.json`:

- 39 natural failures에 outage를 적용 → 위 표 모두 39/39.
- 새 테스트: `test_tool_failed_offers_probe_recovery_and_retry_succeeds`
  — tool_failed 응답의 probe/복구경로/pending 확인 → “다시 시도” → tool_answer 정답.
- 전체 **155 passed**.

## 3. 해석

- fail-closed(정답을 안 만듦)와 “침묵으로 끝내지 않음”을 동시에 충족:
  답은 보류하지만 사용자에게 다음 확인 질문과 복구 경로를 제공.
- 정보도구 outage 후에도 세션을 포기하지 않고 “다시 시도”를 통해 복구 가능.
- “모를 때 모른다고 말한 뒤 외부 도구를 부르도록 유도”의 오류 경로까지 연결.

## 4. 한계

- probe는 일반적인 원문 점검 질문이며, 그 자체로 정답을 찾아주는 판별 질문은
  아니다(문제 형식별 일반 안내).
- “다시 시도”는 동일 prompt를 그대로 재시도; 원문 수정은 사용자 몫.
- retry는 무한 반복을 허용하지 않음: 성공 실패 모두 한 번의 pending 갱신,
  다시 실패하면 다시 복구 안내.
- outage는 handler 교체 합성 장애; 실제 timeout/partial output과 다를 수 있음.
- 전체155 tests.

## 5. 산출물

| 내용 | 경로 |
|---|---|
| recovery plan·retry | `src/hangul_core/unified_dialogue.py` |
| E75 평가 | `src/hangul_core/e75_tool_failed_recovery_eval.py` |
| E75 결과 | `results/hangul_core/e75_tool_failed_recovery/summary.json` |
| 테스트 추가 | `tests/test_hangul_core_tool_protocol.py` (전체155 passed) |

