# HANGUL-CORE E50: 모르겠습니다 → 외부 도구 호출 프로토콜

작성일: 2026-12-26 (KST), 새 목표 Round 48

## 0. 새 지침

> “… 모를 때는 모른다고 확실히 말할 수 있게 하는 것, **그리고 그 이후에
> 외부 도구를 모델이 불러올 수 있도록 유도 하는 것이다!**”

E46에서 검증 실패 시 `verification_failed` + answer=None + “모르겠습니다”까지
구현했다. E50은 그 **다음 단계**로:

1. 모델(통합 대화)이 답을 확정하지 못하면 **구조화된 ToolCall**을 생성
2. 외부 `ToolRegistry`가 도구를 실행
3. 도구 결과를 받아 최종 답을 제시
4. 도구도 실패하면 answer=None으로 “모르겠습니다”를 유지

## 1. 구현 — `tools.py`

- `ToolCall(name, arguments)` — JSON-직렬화 가능한 호출 레코드.
- `ToolResult(ok, output, error, details)`.
- `ToolRegistry`:
  - `register`, `call`, `names`, `describe`
  - 알 수 없는 도구·실행 예외 → 실패 ToolResult (거짓 답을 만들지 않음)
- 첫 도구: **`exact_task_solver`**
  - arguments: `task`, `prompt`
  - 대상: 다섯 과제 모두.
  - `knowledge.parse_color_prompt`(또는 box는 `parse_box_prompt`)로
    시작 상태·연산을 심볼화하고, 지식 팩 전이표의 `apply_sequence`를 직접
    적용.
  - 최종 상태에서 답을 꺼내 `ToolResult(ok=True, output=답)` 반환.
  - box는 질의 위치(`query_position_id`)의 물체를 꺼내는 규칙 반영.
    (초기 구현 버그로 box만 0/20이 나왔고, `state_name.split(separator)[query_position_id]`
    로 고쳐 재검증: 20/20.)

### UnifiedDialogueManager 연결

- `UnifiedDialogueManager.tools = build_default_registry(main.systems)`.
- main 대화의 턴이 `verification_failed`면:
  1. `ToolCall("exact_task_solver", {"task": turn.task, "prompt": 원래메시지})`
     생성 → `last_tool_call` 저장
  2. `tools.call(...)` 실행 → `last_tool_result` 저장
  3. 성공하면 **`tool_answer`**:

```text
검증을 통과하지 못해 단독 추론만으로는 답을 확정할 수 없습니다. 지금은 모르겠습니다.
그래서 외부 도구 `exact_task_solver`를 호출했습니다.
도구 결과: '깊이15' (지식 팩의 전이표를 직접 적용한 계산)
이 답은 신경 코어의 확신이 아니라 외부 도구의 계산 결과입니다.
```

  4. 도구 실패면 `tool_failed`, answer=None.
- 도구 호출 신호는 `u.last_tool_call.to_dict()`/`u.last_tool_result`로 확인 가능.
- 통합 “도와줘”에 도구 목록·설명 추가.
- 통합 “초기화”는 마지막 tool call/result 기록도 삭제.

## 2. E50 평가

`src/hangul_core/e50_tool_protocol_eval.py`
→ `results/hangul_core/e50_tool_protocol/summary.json`:

| 검사 | 결과 |
|---|---:|
| 도구 직접 검사: 5과제에서 20예시씩 (100개) → 정답 | **100/100** |
| OOD에서 신경 코어 검증 실패한 cases | 39 (모두 bracket_depth) |
| 그중 `tool_answer`로 응답 | **39/39** |
| `tool_answer` 정답 | **39/39** |
| 정상 검증 통과 prompt: intent solve이고 tool call 없음 | 과제별 확인 통과 |
| 알 수 없는 도구 호출 → ToolResult ok=False | 통과 |

### E46과의 관계

- `LimitedDialogueManager` 단독은 E46대로 `verification_failed`, answer=None.
- **통합 대화**에서 그 턴이 나오면 도구와 연결됨: “모르겠다”고 말하고
  그 다음 외부 도구를 불러 결과를 사용한다.
- E50에서 도구 호출을 신경 코어가 직접 텍스트로 생성하지는 않는다.
  `UnifiedDialogueManager`가 `verification_failed`를 트리거로 정해진
  ToolCall을 생성하는 **결정론적 tool-use 정책**이다. 구조화된 호출/결과
  인터페이스는 실제 tool calling의 프로토타입.

## 3. 해석

- “모를 때 모른다”를 넘어 **“모르겠으면 외부 도구를 호출해 확인한다”** 로
  진화한 첫 구현.
- E46에서 39개 bracket OOD를 보류했는데 E50은 정확한 지식 전이표 시뮬레이터를
  호출해 39개 모두 올바른 답을 얻었다.
- 도구 결과를 답으로 제시할 때 “신경 코어의 확신이 아니라 도구 계산 결과”라고
  명시해 출처를 분리한다.
- “추론 방법의 다양성” 관점에서 **외부 계산 도구**라는 새 방법 갈래가 추가됨.
- 같은 철학이 E47 affine 후보열거, E49 D7 후보열거와 통함. 그들은 내부 method
  bank이고, E50은 registry를 통한 명시적 외부 도구 호출.

## 4. 한계

- **ToolCall 생성이 결정론적 (검증 실패 → 정해진 도구)**. 신경 코어가 자연어로
  도구 이름·인자를 자유 생성해 선택하는 학습/행동 정책은 아니다.
- 현재 도구는 `exact_task_solver` 하나뿐. affine/D7 후보열거는 아직 이
  ToolRegistry 안에 넣지 않았다.
- 도구는 지식 팩의 전이표를 그대로 사용 → 지식이 틀린 경우 도구도 틀린다.
- 다섯 기본 과제 OOD에서 검증 실패는 bracket_depth39개뿐이라, 다른 과제의
  tool_answer 경로는 도구 직접검사(100개)로만 확인.
- `exact_task_solver`는 지식 팩을 신뢰한 정확 계산이며, 신경 추론이 아니다.
- tool answer도 외부 도구가 반환한 결과를 그대로 사용; 추가 교차검증은 없다.
- 전체 테스트 **124 passed** (tool protocol 테스트2개 추가).

## 5. 다음 라운드

1. **도구를 더 다양하게**: affine/dihedral 후보열거·probe 요청·검색까지 ToolRegistry로.
2. **모델의 도구 선택 정책**: 검증 실패·low confidence 등 신호에 따라
   여러 도구 중 고르기; 실패 시 다른 도구.
3. tool call/trace를 대화 history·CLI 출력에 포함.
4. 도구 비용·지연·권한·검증 책임 정책.

## 6. 산출물

| 내용 | 경로 |
|---|---|
| ToolCall/ToolRegistry/exact solver | `src/hangul_core/tools.py` |
| 검증실패→도구 호출 통합 | `src/hangul_core/unified_dialogue.py` |
| E50 평가 | `src/hangul_core/e50_tool_protocol_eval.py` |
| E50 결과 | `results/hangul_core/e50_tool_protocol/summary.json` |
| 테스트 | `tests/test_hangul_core_tool_protocol.py` (전체124 passed) |

