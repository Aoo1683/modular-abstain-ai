# HANGUL-CORE E53: 구조화된 도구 trace와 CLI 표시

작성일: 2026-12-26 (KST), 새 목표 Round 51

## 0. 한 줄 결과

E50/E52의 도구 호출을 사용자·개발자가 관찰할 수 있게 만들었다.

- `UnifiedDialogueManager.tool_events`에 도구 호출·결과·후속 intent 기록
- `chat_cli.run_cli`가 도구 호출 시 “도구 호출: {call JSON}” 줄을 출력
- `초기화`는 `tool_events`도 비움

## 1. 구현

### `UnifiedDialogueManager`

새 attribute:

```python
self.tool_events: list[dict] = []
```

E50의 `_tool_after_verification_failure`에서 도구 실행 후:

```json
{
  "task": "bracket_depth",
  "call": {"name": "exact_task_solver", "arguments": {"task": "...", "prompt": "..."}},
  "result_ok": true,
  "output": "깊이15",
  "error": null,
  "next_intent": "tool_answer"
}
```

를 append. 도구 실패 시 `next_intent="tool_failed"`, output=null.
`_reset_both()`에서 `tool_events=[]`.

### `chat_cli.run_cli`

- `turn=manager.handle(line)` 후 `manager.last_tool_call`이 있으면
  `도구 호출: {json.dumps(call.to_dict(), ensure_ascii=False)}` 출력.
- 기존 `모델: {reply}`는 그대로.
- 도구를 안 쓴 일반 대화에는 출력 없는 기존 동작.

## 2. E53 검증

`src/hangul_core/e53_tool_trace_eval.py`
→ `results/hangul_core/e53_tool_trace/summary.json`:

- 실제 bracket_depth OOD 검증 실패 prompt에서 `tool_answer`,
  tool_event_count=1.
- event의 call.name=`exact_task_solver`, next_intent=`tool_answer`.
- 같은 prompt를 CLI에 stdin 흐름으로 투입: 출력에 “도구 호출:”
  + exact_task_solver JSON 포함.
- `초기화` 뒤 tool_events=[].
- 새 테스트: 기존 tool protocol 테스트에 tool_events 확인 추가,
  CLI 도구 호출 출력 테스트 추가 → 전체 **126 passed**.

## 3. 해석

- “모르겠다→도구 호출”의 판단 경로를 **투명하게** 남긴다.
  사용자는 어느 도구가 어떤 인자로 호출됐고 결과가 무엇인지, 그래도
  신경 코어가 아니라 도구 계산이라는 걸 확인할 수 있다.
- E50의 `last_tool_call/result`는 마지막 1건만 보였지만 `tool_events`는
  세션 기록을 쌓는다(초기화 전까지).
- 디버깅·평가·향후 도구 선택 정책 학습의 로그 기반을 마련.

## 4. 한계

- 도구 호출은 여전히 main `verification_failed`에서만 자동 발생.
  affine/D7 candidate-search는 ToolRegistry를 경유하지 않는 내부 호출이라
  이 trace/tool_events에 안 남는다.
- CLI는 `last_tool_call`만 보고 출력하므로 한 턴에 여러 도구 호출이 있는
  future에는 확장 필요.
- `tool_events`는 메모리 내에만 있고 파일 로그 영속화·ID·타임스탬프·토큰
  비용 등은 없다.
- `초기화`가 tool trace도 지우므로 감사(audit) 용도로는 별도 로그가 필요.
- 도구 출력이 길면 CLI JSON 줄이 매우 길어질 수 있음(prompt 원문 포함).
- 전체 테스트 126 passed.

## 5. 산출물

| 내용 | 경로 |
|---|---|
| tool_events 기록 | `src/hangul_core/unified_dialogue.py` |
| CLI 도구 호출 출력 | `src/hangul_core/chat_cli.py` |
| E53 평가 | `src/hangul_core/e53_tool_trace_eval.py` |
| E53 결과 | `results/hangul_core/e53_tool_trace/summary.json` |
| 테스트 | `tests/test_hangul_core_tool_protocol.py`, `test_hangul_core_chat_cli.py` (전체126 passed) |

