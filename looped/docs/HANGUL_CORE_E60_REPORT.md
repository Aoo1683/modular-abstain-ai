# HANGUL-CORE E60: 원자 프로그램 반증 대화·승격 도구 후속 턴 trace

작성일: 2026-12-26 (KST), 새 목표 Round 58

## 0. 한 줄 결과

E58/E59의 원자 프로그램 가설귀납·도구 승격을 **Unified 한국어 대화·trace**에
연결했다. 새 “원자 규칙” prompt로 예시를 받고, 답 후보가 갈리면
**판별 상태를 한국어 probe로 질문**하며, 후속 관찰 후 함수까지 유일해지면
`induced_rule_N`을 임시 도구로 registry에 승격한다.
“그 규칙으로 X 다음은?” 후속 질문은 그 승격 도구를 실제 호출한다.

### E60 결과 (E58과 같은 700 비-affine 타깃, active loop)

| 항목 | 결과 |
|---|---:|
| program_solved | **513** |
| program_abstain | **187** |
| 고유확정 → induced_rule_N 승격 | **491** |
| “그 규칙으로 X 다음은?” 후속 도구 적용 | **40/40 정답** |
| 질문 제안 trace event | 2,066 |
| 승격 trace event | 491 |
| induced rule application event | 40 |
| 초기화 후 승격 도구 | 0 |
| 초기화 후 tool_events | 0 |
| 초기화 후 active | None |

prompt 형식:

```text
원자 규칙을 예시로 알려줄게.
상태 수: 7
예시: 영→영, 일→일
질문: 이 다음은?
```

- “원자 규칙” 마커로 기존 affine(“일차 규칙”), D7(“이동·반사 규칙”),
  permutation prompt와 라우팅 분리.
- 답 후보가 여럿이면 `program_ambiguous`: 생존 가설 수, 가능한 답,
  판별 probe 질문. 후속 `상태→상태`를 pending에 추가.
- 후속 관찰이 기존 후보와 모순이면 pending 유지하고 `program_inconsistent`.
- 모든 생존 가설이 질문 답에 동의하면 `program_solved`.
- 그중 함수까지 유일하면 승격; 질문 답만 일치하는 multi-success는 답은 하되
  승격하지 않음.
- 확정 없는 187개는 `program_abstain`, answer=None, “지금은 모르겠습니다.”

## 1. 구현

### program_dialogue.py — `ProgramInductionDialogue`

- `make_program_prompt`, `parse_program_prompt`, `looks_like_program_prompt`.
- `parse_program_rule_query("그 규칙으로 이 다음은?")`.
- `PendingProgramEvidence`.
- `_solve_turn`:
  - `AtomicProgramInducer.consistent` → 가설 반증.
  - 답 후보 unique → 답 + (unique function) promoter.promote.
  - 답 후보 다수 → active distinguishing probe; pending; trace proposal event.
  - probe 불가 → program_abstain answerNone.
- `_apply_promoted_tool`: `ToolCall(induced_rule_N, {"x": ...})` →
  tools.call → `induced_rule_applied`, trace event.
- `handle`: 초기화 시 생성 도구 전부 demote·event/pending clear;
  “왜?”, “답만” 지원.
- tool_events에 `program_query_proposal`, `program_promotion`,
  `induced_rule_application` 기록.

### unified_dialogue.py

- `self.program = ProgramInductionDialogue(self.tools)`.
- `_route`: 원자 규칙 prompt, pending arrow 후속, active program의
  “규칙으로 X”/followup 질문을 program으로 라우팅.
- korean/d7/affine route와 같이 `_adopt_dialogue_tool_trace(self.program)`.
- 통합 help에 원자 프로그램 설명 추가; 초기화 시 program도 초기화.

## 2. 검증

`src/hangul_core/e60_program_dialogue_eval.py`
→ `results/hangul_core/e60_program_dialogue/summary.json`:

- 700 타깃 대화 루프: intent_counts `program_solved=513`,
  `program_abstain=187`.
- 고유확정 승격491. 후속 40건은 `induced_rule_applied`, 40/40 정답.
- event_kind_counts: program_query_proposal2066, program_promotion491,
  induced_rule_application40.
- 초기화 후 promoted_tools0, tool_events0, active None.
- 새 테스트2개:
  1. program_ambiguous→probe→program_solved→induced_rule_0 승격→
     “그 규칙으로 …” 후속 도구 호출 정답→초기화 demote.
  2. identity/질문 상태만 구별 가능한 경우 `program_abstain`, answerNone,
     승격 없음.
- 전체 **138 passed**.

## 3. 해석

- “미리 정의된 후보군 밖” 원자 프로그램 가설이 이제 **실제 대화**에서
  반증→능동 질문→확정→도구 승격→후속 재사용까지 한 흐름을 탄다.
- E59에서 registry-level로만 검증했던 후속 호출이 Unified·CLI에서도
  (원자 규칙 prompt와 “규칙으로 X” 후속에 한해) 가능해졌다.
- trace가 질문 제안·승격·도구 적용까지 기록되어 “무엇을 물었고 어떤
  가설이 도구가 됐는지” 관찰 가능.
- 187개는 answerNone으로 정직 보류.

## 4. 한계

- 원자 규칙 대화는 E60에서 새로 만든 offline/embedded dialogue의 좁은
  “원자 규칙” prompt·“그 규칙으로 X” 후속만 지원. 자유한국어 일반화 없음.
- 승격 도구는 현재 대화 세션 내부 `tools` registry에만 존재; 저장·공유·
  다른 세션으로의 이전 없음. 초기화가 모두 demote.
- 후속 도구 적용 검증은 40/40 표본; 전체 491개 후속 질문 정확도는 E59의
  7입력 검증으로만 일치(동일 값).
- 대화 `tool_events`에는 질문 제안 같은 비-호출 event도 섞여 있음;
  schema 정규화/영속화 없음.
- E58의 passive/random 기준선·실패187개는 그대로; active 이득은 조건부.
- `program_ambiguous` 중간 턴은 intent_counts에 안 잡히고 trace event로만
  드러남.
- 전체 138 tests.

## 5. 다음 라운드

1. **자율 도구 시퀀스 조합 탐색(지침1)**: 단일 도구 실패 시 기존 도구+연산의
   짧은 시퀀스를 탐색·검증하는 loop와 비용 비교.
2. 승격 도구를 전체 대화·tool_events trace schema에 정식 연결.
3. 반증 dialogue prompt 자유 표현 확장.
4. 도구 call 비용·성공률 통계와 기각 기준.

## 6. 산출물

| 내용 | 경로 |
|---|---|
| 원자 프로그램 대화 | `src/hangul_core/program_dialogue.py` |
| Unified 통합 | `src/hangul_core/unified_dialogue.py` |
| E60 평가 | `src/hangul_core/e60_program_dialogue_eval.py` |
| E60 결과 | `results/hangul_core/e60_program_dialogue/summary.json` |
| 테스트 | `tests/test_hangul_core_program_dialogue.py` (전체138 passed) |

