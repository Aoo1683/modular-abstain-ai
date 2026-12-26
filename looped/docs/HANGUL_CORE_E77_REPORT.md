# HANGUL-CORE E77: 일관된 trace 스키마·실제 벽시계 latency 계측

작성일: 2026-12-26 (KST), 새 지침 Round 74

## 0. 한 줄 결과

새 지침 2번 후반부를 구현: 개별 도구 호출·질문 제안·승격·실패를 구분하는
**공통 trace 스키마**와 `time.perf_counter` 기반 실제 latency를 도입.

### E77 확인

- kinds after program flow: `probe_proposal`, `promotion`, `tool_call`
- kinds after outage flow: + `failure`
- required fields 모두 충족 9/9, seq contiguous
- sources: tool_event 6, registry_call 3
- kind counts: probe_proposal2, promotion1, tool_call5, failure1
- latency samples3: median0.0061ms, p95=0.0061ms, max0.0175ms
- turn latency median0.9689ms, p95 2.3816ms
- call_history_len 3 == registry_call trace3
- 전체 **157 passed**.

## 1. 공통 trace 스키마

`UnifiedDialogueManager.trace`의 각 레코드:

```text
seq: int              # 전역 연속 번호
turn: int             # 사용자 turn 번호
kind: str             # tool_call | probe_proposal | promotion | failure | analysis
source: str           # tool_event | registry_call
name: str | None      # 도구 이름
status: str           # ok | failed | proposed | promoted | ...
latency_ms: float|None
cost_units: float|None
details: dict
(optional raw_kind)
```

### kind 분류

- `probe_proposal`: program_query_proposal, tool_sequence_probe_proposal
- `promotion`: program_promotion
- `failure`: tool_failed / solve_tool_error / result_ok=False
- `tool_call`: call을 가진 도구 호출 이벤트, 그리고 모든 registry_call
- `analysis`: 그 외의 도구 시퀀스 solve/분석 결과

### turn 요약 (`trace_turns`)

`turn, intent, task, active, latency_ms, tool_call_count,
tool_call_latency_ms, tool_event_count`를 매 handle마다 기록.
`trace_summary()`는 n_events/n_turns/kinds/sources/latency 통계를 반환.

## 2. latency·비용 계측

- `ToolRegistry.call`을 `perf_counter`로 감싸
  `call_history`에 `name, arguments, ok, output, error, latency_ms` 기록.
- Unified `handle` wrapper가 실제 turn elapsed를 재고,
  이전 `tool_events`와 `call_history` 증가분을 trace로 정규화.
- `cost_units`: 현재 registry_call 한 번=1.0의 호출 수 count(비용 가중 아님).
- 실제 latency는 handler 호출 구간만: 모델 로딩/입력 파싱 등 비포함.

## 3. 검증

`src/hangul_core/e77_unified_trace_eval.py`
→ `results/hangul_core/e77_unified_trace/summary.json`:

- program target `add3·mul3·sq`: program_solved, probe_proposal·promotion·
  induced_rule_applied(tool_call) trace 확인.
- 같은 세션에서 outage→tool_failed→“다시 시도”→tool_answer: failure trace 확인.
- 새 테스트1개: `test_unified_trace_has_common_schema_and_wall_clock_latency`.
- 전체157 passed.

## 4. 한계

- 한 번의 tool call이 `tool_event`와 `registry_call` 양쪽에 잡혀 trace record가
  중복으로 2번 보임(의도적: 이벤트 요약과 실제 계측 분리). kind count를
  “실제 호출 수”로 해석하면 안 됨; 실제 호출은 registry_call를 봐야 함.
- latency는 `perf_counter` 한 번 측정·소수 샘플(3)이며 분산 큼; 모델 추론,
  IO, 프롬프트 파싱, 대화 전송 등은 미포함.
- `call_history`·`trace`는 무한 누적(리셋 시 tool_events는 비우지만 trace는 유지);
  장기 세션 메모리 관리 정책은 아직 없음.
- `details`에 arguments 원문이 그대로 들어가 긴 prompt 중복 저장됨.
- cost_units는 단순 호출 수; 토큰/time 가중 비용 모델 아님.
- trace는 Unified wrapper 경유 호출만 기록; dialogue 내부 직접 호출이나
  Unified 밖 standalone dialogue는 자체 trace 없음.
- 전체157 tests.

## 5. 산출물

| 내용 | 경로 |
|---|---|
| call latency history | `src/hangul_core/tools.py` |
| Unified trace/trace_turns/wrapper | `src/hangul_core/unified_dialogue.py` |
| E77 평가 | `src/hangul_core/e77_unified_trace_eval.py` |
| E77 결과 | `results/hangul_core/e77_unified_trace/summary.json` |
| 테스트 | `tests/test_hangul_core_unified_dialogue.py` (전체157 passed) |
