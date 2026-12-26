# HANGUL-CORE E55: n5·n6 부분 순열 대화도 permutation_candidate_search 경유

작성일: 2026-12-26 (KST), 새 목표 Round 53

## 0. 한 줄 결과

E54에서 affine·D7 대화는 ToolRegistry를 경유하게 했지만, n5/n6
`KoreanInductionDialogue`의 부분증거 분석은 여전히
`analyze_partial_permutation`을 직접 호출했다. E55에서 unified 경로의
Korean 대화도 `permutation_candidate_search` tool을 경유하게 했다.

### E55 결과 (Unified 대화, n−2 예시 → probe 1회)

| n | 표본 | ambiguous | tool event (초기) | probe 후 resolved | correct |
|---:|---:|---:|---:|---:|---:|
| 5 | 200 | 200 | 200 | 200 | **200/200** |
| 6 | 200 | 200 | 200 | 200 | **200/200** |

- 각 표본은 `permutation_ambiguous` → `permutation_candidate_search`
  호출 → probe 질문 → 후속 관찰 → `permutation_solved`.
- 초기 분석1 + 후속 분석2(관찰 검증 + 후속 partial_answer 분석)로 표본당3건;
  E56 전체-merge 후 재실행에서 Unified.tool_events=1,200
  (이전 800은 마지막 event만 채택하던 시점 값).
- Unified.last_tool_call이 `permutation_candidate_search`로 채택됨.

## 1. 구현

### korean_induction_dialogue.py

- `KoreanInductionDialogue(systems, tools=None)`.
- `from_checkpoints(..., tools=None)`.
- `self.last_tool_call`, `last_tool_result`, `tool_events`.
- `_partial_status(n, demo_before, demo_after, query)` 추가:
  - tools가 있으면 `ToolSelector.select("permutation_partial", ...)` →
    `tools.call(...)`.
  - result.details를 기존 `render_partial_status`/`_partial_answer`가
    사용하는 필드(status, n_candidates, candidate_answers, probe_state,
    n_states)로 `SimpleNamespace` 변환.
  - tools가 없으면 기존 `analyze_partial_permutation` 직접 호출(호환).
- `_partial_answer`와 pending 후속 관찰/설명 경로가 모두
  `_partial_status` 사용.
- 초기화 시 tool_events 삭제; handle 시작 시 last_tool_call/result reset.

### unified_dialogue.py

- `self.korean.tools = self.tools` 주입.
- korean route 후 `_adopt_dialogue_tool_trace(self.korean)` 호출 →
  Unified.last_tool_call/result와 tool_events로 채택.

## 2. 검증

`src/hangul_core/e55_permutation_dialogue_tool_registry_eval.py`
→ `results/hangul_core/e55_permutation_dialogue_tool_registry/summary.json`:

- n5: n=200, ambiguous200, tool_events200(초기), resolved200, correct200.
- n6: n=200, ambiguous200, tool_events200(초기), resolved200, correct200.
- Unified.tool_events_total=1,200 (초기1 + 후속2 tool call ×400표본;
  E56 trace 전체 병합 후 재실행 기준).
- 새 테스트1개 추가: n5 partial prompt → tool trace 확인 →
  `초록→보라` 후속 → `permutation_solved` answer 빨강.
- 기존 테스트 전체 유지 → **128 passed**.

## 3. 해석

- 이제 main의 exact_task_solver, affine/D7의 candidate_search에 이어
  n5/n6 부분 순열의 `permutation_candidate_search`까지 모두 같은
  ToolCall/ToolResult/trace 흐름을 탄다.
- 대화 내부 후보분석이 도구 registry로 노출된다는 점에서 E54의 남은
  “direct 경로” 한계를 대부분 해소.
- 이 도구 역시 순열 구조·부분 쌍대칭 가정의 기호적 계산이며 neural
  추론 개선은 아니다.

## 4. 한계

- **전체 순열 해석(예시 n−1개, 신경 코어 사용) 경로는 그대로 neural
  `systems[n].answer`** 이며 ToolRegistry를 경유하지 않는다. 도구 경유는
  부분증거(ambiguous) 경로만.
- tool_events는 후속 관찰 포함 한 질문 흐름에서 2건 이상 쌓이고,
  Unified.tool_events는 각 대화 turn의 마지막 event 1개만 복사.
  따라서 전체 세부 호출은 `u.korean.tool_events`를 봐야 함.
- `SimpleNamespace` 어댑터는 details 필드가 바뀌면 깨질 수 있음(스키마 고정 필요).
- 도구 선택은 deterministic kind→name 매핑.
- tool_events는 메모리 내에만 있으며 영속 로그·비용 집계 없음.
- 전체 128 tests.

## 5. 다음 라운드

1. 전체 순열 신경 추론도 실패/불확실 시 `permutation_candidate_search`/
   exact solver fallback으로 보강.
2. tool trace 전부 누적 merge + schema 정규화.
3. 한국어 자유 표현 변형을 affine·D7로 확장.
4. 도구 선택 정책을 상황·비용·신뢰도 기반으로 확장.

## 6. 산출물

| 내용 | 경로 |
|---|---|
| Korean 대화 tool 경유 | `src/hangul_core/korean_induction_dialogue.py` |
| Unified tools 주입·trace | `src/hangul_core/unified_dialogue.py` |
| E55 평가 | `src/hangul_core/e55_permutation_dialogue_tool_registry_eval.py` |
| E55 결과 | `results/hangul_core/e55_permutation_dialogue_tool_registry/summary.json` |
| 테스트 | `tests/test_hangul_core_unified_dialogue.py` (전체128 passed) |
