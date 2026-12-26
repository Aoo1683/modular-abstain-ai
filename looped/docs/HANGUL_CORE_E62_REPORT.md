# HANGUL-CORE E62: 도구 시퀀스 조합 대화 + 능동 판별 질문

작성일: 2026-12-26 (KST), 새 목표 Round 60

## 0. 한 줄 결과

E61의 도구 시퀀스 조합을 **Unified 한국어 대화·trace**에 연결하고,
이전에 답이 갈려 보류하던 12개 타깃에 **질문 아닌 미관찰 상태 판별 probe**를
능동 질문했다.

### E62 결과 (E61과 같은 74개 비단일 합성 타깃, 3예시+질문)

| 항목 | 결과 |
|---|---:|
| 첫 턴 tool_sequence_solved | 62 / 74 |
| tool_sequence_ambiguous → probe | 12 |
| 추가 probe 1회 후 해결 | **12 / 12** |
| 최종 tool_sequence_solved | **74 / 74 = 100%** |
| 질문 총 횟수 | 12 (타깃당 최대 1) |
| trace: tool_sequence_solve | 86 |
| trace: tool_sequence_probe_proposal | 12 |

- E61 passive 완전열거: 62/74 (오답0, 보류12).
- E62 active: 추가 질문1회로 전부 **정답 74/74**. (E61의 12 보류를 해소)
- 답이 하나로 정해지는 경우만 `tool_sequence_solved`; probe가 없으면 abstain.

## 1. 구현

### tool_sequence_dialogue.py — `ToolSequenceDialogue`

- “도구 조합 규칙” prompt parser:
  ```text
  도구 조합 규칙을 예시로 알려줄게.
  상태 수: 7
  예시: 영→영, 일→일, 이→이
  질문: 삼 다음은?
  ```
- 내부 registry: E61의 unary 도구 5개
  (`seq_add1`, `seq_mul2`, `seq_sq`, `seq_mul6`, `seq_add4`)를
  `build_unary_tool_registry`로 등록.
- `_solve_turn`:
  - `ToolSequenceComposer.solve(..., mode="memo")`로 길이1~3 시퀀스 탐색.
  - 생존 시퀀스가 없으면 inconsistent; answer_candidates 하나면 solved.
  - 여럿이면 `_choose_probe`: 미관찰·질문 아닌 x마다
    관찰 후 남는 질문답 후보 bucket 제곱합 최소화 → 판별 probe 선택.
  - pending 저장, `tool_sequence_probe_proposal`, ambiguous 응답.
- 후속 `상태→상태` 관찰:
  - 새 예시로 다시 solve; 모순이면 pending 유지, 일치 후보 있으면 재계산.
- `tool_sequence_solved`에서 thought/answer, trace event `tool_sequence_solve`.
- “왜?”, “답만”, 초기화, 도움말 지원.

### unified_dialogue.py

- `self.toolseq = ToolSequenceDialogue()` 추가.
- “도구 조합 규칙” prompt / pending arrow / active followup route.
- `_adopt_dialogue_tool_trace(self.toolseq)`로 event 채택.
- 통합 help에 도구 조합 규칙 안내; 초기화 시 toolseq 초기화.

## 2. 검증

`src/hangul_core/e62_tool_sequence_dialogue_eval.py`
→ `results/hangul_core/e62_tool_sequence_dialogue/summary.json`:

- n=74; `initial_solved=62`, `initial_correct=62`;
  `probe_resolved=12`, `probe_correct=12`, `probes_total=12`,
  `max_probes_per_target=1`.
- `final_counts={"tool_sequence_solved":74}`.
- `event_kind_counts={"tool_sequence_solve":86,
  "tool_sequence_probe_proposal":12}`.
- 새 테스트1개:
  E61 타깃 중 ambiguous 사례를 Unified 대화로 probe→tool_sequence_solved→정답,
  active=toolseq, trace kind 확인.
- 전체 **143 passed**.

## 3. 해석

- “모르겠다”로 끝내지 않고 **남은 시퀀스 가설들을 가르는 질문**을 생성해
  한 번의 추가 관찰로 모두 확정.
- E61의 단일도구 0/74 → 완전열거 62/74 → active probe **74/74**의 단계적
  성공률 상승.
- E58/E60 원자 프로그램 대화와 함께, 원자 프로그램·도구 시퀀스 두 영역 모두
  “판별 질문→응답→확정” 대화 루프를 가진다.
- tool_sequence_solve event에 생존 후보 수·답 후보·calls를 기록해 trace 가능.

## 4. 한계

- 여전히 **고정 5도구·깊이≤3·Z₇ 단일변수**의 작은 공간. 완전열거가 가능함.
- “전수 탐색 대비” 개선은 **능동 질문이라는 추가 관찰** 덕분이며,
  같은 질문을 하는 어떤 완전탐색도 같은 74/74에 도달할 수 있다.
  E61의 naive/prefix/memo 비용 결론과는 별개.
- 질문은 1회로 해결됐지만, 일반적으로는 예산·질문 비용 관리 필요.
- `ToolSequenceDialogue`는 자체 `build_unary_tool_registry`를 사용; Unified의
  메인 tools registry(발명 도구 E60 포함)와 아직 통합되지 않음.
- 개별 `seq_*` ToolCall은 Unified.tool_events에 저장되지 않고,
  `tool_sequence_solve` aggregate event만 남는다(호출별 trace 아님).
- 후속 질문 시 전체 시퀀스 탐색을 다시 실행하므로 calls 비용은 E61 최적화
  그대로가 아니며, active loop의 calls는 summary에 기록하지 않았다.
- 전체143 tests.

## 5. 다음 라운드

1. E60 발명 도구 catalog를 toolseq 도구집합에 결합(발명 규칙도 시퀀스 조합).
2. 개별 ToolCall trace 및 calls 총비용 측정.
3. 질문 예산·다중 probe 비용·최악 경우 처리.
4. active probe 기준을 random/fixed 기준선과 비교해 이득 검증.

## 6. 산출물

| 내용 | 경로 |
|---|---|
| 도구 시퀀스 대화 | `src/hangul_core/tool_sequence_dialogue.py` |
| Unified route·trace | `src/hangul_core/unified_dialogue.py` |
| E62 평가 | `src/hangul_core/e62_tool_sequence_dialogue_eval.py` |
| E62 결과 | `results/hangul_core/e62_tool_sequence_dialogue/summary.json` |
| 테스트 | `tests/test_hangul_core_tool_sequence_dialogue.py` (전체143 passed) |

