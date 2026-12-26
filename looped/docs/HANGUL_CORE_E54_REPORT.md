# HANGUL-CORE E54: affine·D7 대화 후보열거도 ToolRegistry 경유로 통일

작성일: 2026-12-26 (KST), 새 목표 Round 52

## 0. 한 줄 결과

E52·E53에서 남긴 “affine/D7 대화의 후보열거는 내부 함수 직접 호출이라
tool trace에 안 남는다” 한계를 줄였다.

- ToolRegistry의 후보 도구 결과에 `candidate_functions` 추가
- `AffineInductionDialogue(tools=...)`와 `DihedralConsensusDialogue(tools=...)`가
  후보 분석을 registry 경유
- UnifiedDialogueManager가 동일 registry를 두 대화에 주입
- 대화가 만든 tool trace를 Unified의 `last_tool_call`/`tool_events`로 채택
  → CLI trace 출력에도 반영

### E54 확인 (실제 통합 대화)

| 대화 | intent | tool event | call |
|---|---|---|---|
| affine 2예시 prompt | `affine_solved` answer=육 | 1 | `affine_candidate_search` |
| D7 2예시 prompt | `d7_consensus_solved` answer=달 | 1 | `dihedral_candidate_search` |

- `u.last_tool_call`이 각 대화의 도구 호출과 일치.
- `u.tool_events` 누적 2건.
- 기존 정답·후보·probe 동작 유지: 전체 테스트 **127 passed**.

## 1. 구현

### tools.py

- `affine_candidate_search`/`dihedral_candidate_search` details에
  `candidate_functions` (매칭된 (a,b) 목록) 추가.
- 기존 details(status, n_candidates, answer_candidates, probe_state) 유지.

### affine_dialogue.py

- `AffineInductionDialogue(tools=None)`.
- `self.tools`, `last_tool_call`, `last_tool_result`, `tool_events`.
- `_analysis_text`:
  - tools가 있으면 `ToolSelector.select("affine_partial", ...)` →
    `tools.call` → details의 `candidate_functions`/`answer_candidates` 사용.
  - tools가 없으면 기존 직접 `affine_candidates` 경로(단독 사용 호환).
  - tool event에 kind/call/result_ok/output/details 기록.
- 초기화 시 tool_events도 삭제; handle 시작마다 last_tool_call/result reset.

### dihedral_dialogue.py

- `DihedralConsensusDialogue(models, threshold, fallback, tools=None)`;
  `from_wide_d7_checkpoints(..., tools=None)`.
- `_candidate_info(before, after, query)`:
  - tools 있으면 `dihedral_partial` ToolCall → details 사용.
  - 없으면 기존 후보열거 계산.
- `_partial_turn`(1예시 후보→probe)과 fallback 검증(2예시)이 이 정보를 사용.
- pending 후속 관찰에서도 `_candidate_info` 경유.
- tool_events·last_tool_call/result 기록, 초기화 시 clear.

### unified_dialogue.py

- `self.affine.tools = self.tools`; `self.d7.tools = self.tools` 주입.
- `_adopt_dialogue_tool_trace(dialogue)`:
  - 대화의 `last_tool_call`/`last_tool_result`를 Unified에 복사,
    `tool_events` 마지막 event를 Unified.tool_events에 append.
- route affine/d7 후 호출해 CLI `도구 호출:` 표시에도 반영.

## 2. 검증

`src/hangul_core/e54_dialogue_tool_registry_eval.py`
→ `results/hangul_core/e54_dialogue_tool_registry/summary.json`:

- affine: tool_event_count1, last_call.name=`affine_candidate_search`,
  args demo_before [0,1], demo_after [6,6], query0; Unified last_call 동일.
- D7: tool_event_count1, last_call.name=`dihedral_candidate_search`;
  `d7_consensus_solved` answer=달.
- Unified.tool_events total2.
- 새 테스트1개 추가: 정답/tool event/`u.last_tool_call`/`u.tool_events` 확인.
- 기존 E47·E51 동작은 전체 테스트에서 유지(정답률 결과 수정 없음).
- 전체 **127 passed**.

## 3. 해석

- 이제 affine/D7 대화의 후보열거·검증도 같은 ToolCall/ToolResult 프로토콜을
  통해 기록된다. “대화 → 도구 호출 → 결과”가 사용자·개발자에게 일관된
  trace로 보인다.
- E50의 main 검증실패→exact_task_solver, E54의 affine/D7 candidate_search가
  모두 같은 registry/selector/tool_events를 공유.
- E53의 trace 공백을 줄이고, “도구를 부를 수 있는 모델”이라는 objective의
  일관성을 높임.

## 4. 한계

- **n=5·n=6 순열 대화(`KoreanInductionDialogue`)의 부분증거 분석은 아직
  ToolRegistry를 경유하지 않는다.** `permutation_candidate_search` 도구는
  E52에서 존재하지만 대화는 direct `analyze_partial_permutation`을 사용.
- 도구 선택은 여전히 deterministic `kind→name` 매핑; 모델이 도구 이름/인자를
  자유 선택·학습하지 않는다.
- Unified._adopt_dialogue_tool_trace는 대화의 마지막 event 1개만 복사;
  한 턴에 여러 후보검색 호출이 있으면 Unified.tool_events는 마지막 하나만
  기록하고, 대화 자체 tool_events에는 전부 남는다.
- tool_events는 메모리 내 기록; 영속 로그·감사·비용 집계 없음.
- 후보열거는 여전히 알려진 함수족(affine49·D7 14)에 의존.
- 전체 127 tests.

## 5. 다음 라운드

1. n5/n6 순열 대화도 `permutation_candidate_search` registry 경유로 통일.
2. tool trace 전부를 Unified로 옮기는 누적 merge(현재 마지막1개만).
3. tool trace/CLI 표시 시 후보·probe details 요약.
4. 한국어 자유 표현 변형을 affine·D7로.

## 6. 산출물

| 내용 | 경로 |
|---|---|
| 후보 도구 details 확장 | `src/hangul_core/tools.py` |
| affine 대화 registry 경유 | `src/hangul_core/affine_dialogue.py` |
| D7 대화 registry 경유 | `src/hangul_core/dihedral_dialogue.py` |
| Unified tool 주입·trace 채택 | `src/hangul_core/unified_dialogue.py` |
| E54 평가·결과 | `src/hangul_core/e54_dialogue_tool_registry_eval.py`, `results/hangul_core/e54_dialogue_tool_registry/summary.json` |
| 테스트 | `tests/test_hangul_core_unified_dialogue.py` 등 (전체127 passed) |

