# HANGUL-CORE E74: clarify 후속 답으로 원래 prompt 재개

작성일: 2026-12-26 (KST), 새 목표 Round 71

## 0. 한 줄 결과

E73의 `clarify_rule_family`가 일회성 안내로 끝나지 않고, 다음 사용자 턴에
family 이름을 말하면 **ambigous 원래 prompt를 기억해 그 family로 재개**한다.

### E74 결과 (4 family × 다른 family 3개 = 12 조합)

| 항목 | 결과 |
|---|---:|
| mixed prompt → `clarify_rule_family` | **12 / 12** |
| `pending_clarification` 저장 | 12 / 12 |
| Korean family label 응답 처리 | 12 / 12 |
| 올바른 family 대화로 재개 | **12 / 12** |
| clarify 후 정상 대화 intent | 12 / 12 |
| 기대답 대비 정답 (affine·D7·toolseq 각3) | **9 / 9** |
| program 재개 (정상 `program_ambiguous`) | 3 / 3 |

## 1. 구현

### unified_dialogue.py

- `self.pending_clarification` 추가:
  - clarify 응답 시 `{"text": 원문, "families": 후보 family들}` 저장.
  - `_reset_both`·초기화 시 삭제.
- `_resolve_clarification(text)`:
  - 사용자 답에서 family 표지 감지 (예: 일차함수, 이동·반사, 원자 프로그램,
    도구 조합). 후보 중 정확히1개면 진행.
  - `parse_paraphrase_prompt(pending["text"], family)` →
    `canonical_prompt_for(...)` → 해당 대화(affine/d7/program/toolseq)로 전달.
  - family가 아니거나 여러 개면 `clarify_rule_family` 유지(재질문).
  - 선택 family로 원문 parse 실패 시 `clarification_parse_failed`, answerNone.
- pending 상태라도 새 입력에 예시/예제/힌트/질문/화살표 등의 새 prompt 표지가
  있으면 이전 pending을 버리고 새 prompt로 처리(회귀 방지).
- help/reset 경로는 기존 유지.

### seven_state_paraphrase.py — 회귀 버그 수정

- clarify용 덧붙임 문장 “참고: **이** 규칙은 … **일** 수도 있습니다”의
  단음절 state-유사 단어가 query 후보로 잡히는 문제를 발견.
- query 추출: 남은 state-mention 중 마지막을 쓰기 전에
  **“<state> 다음”의 state를 우선** 선택. 없을 때만 예전 fallback.
  - `_QUERY_NEXT_RES` 추가.
  - 예: 진짜 질문 `사 다음은?`이고 뒤에 “이 규칙…일 수도”가 있어도 query=사.
- `canonical_prompt_for(family,before,after,query)` 공개 helper 추가.

## 2. 검증

`src/hangul_core/e74_clarification_followup_eval.py`
→ `results/hangul_core/e74_clarification_followup/summary.json`:

- 12 mixed prompt: clarify12, pending_set12, label_reply12,
  resumed_family12, resolved_after_clarify12, expected_answer_correct9.
- 예: affine+d7 혼합 → “일차함수” → active affine, affine_solved 삼;
  toolseq+program 혼합 → “도구 조합” → active toolseq, tool_sequence_solved 삼.
- E72 regression 400/400 roundtrip, 20/20 route.
- E73 regression 12/12 clarify 유지.
- 새 테스트2개: clarify follow-up 재개, query-extraction 회귀.
  - 첫 테스트는 우연히 query가 `이`와 같아 버그를 못 잡았으므로
    toolseq query4 사 + trailing note로 별도 회귀 테스트 추가.
- 전체 **154 passed**.

## 3. 해석

- “어떤 규칙인지 모르겠다”고 되물은 뒤 사용자의 간단한 family 답을 기억해
  원래 문제를 이어서 푸는 **단순 multi-turn clarification** 완성.
- family 추측을 안 하면서도 대화를 포기하지 않고 원래 예시를 재개.
- 단음절 상태명 `이·일`의 언어 중의성으로 query가 오염되던 실제 버그를
  자연어 테스트로 발견·수정.

## 4. 한계

- clarification은 한 번의 pending에 대해 family label 응답만 지원;
  사용자의 복잡한 문장·간접 표현·번복은 제한적.
- family label은 표지 문구 기반; “일차 쪽”, “두 번째” 같은 표현 미지원.
- selected family가 원문과 안 맞으면 parse 실패 안내 후 pending 유지.
- E74 mixed prompts는 valid base family에 다른 family 문구를 덧붙인 합성12건.
- E72 parse roundtrip은 token 수준이며 자유생성 이해는 여전히 별개.
- 전체154 tests.

## 5. 산출물

| 내용 | 경로 |
|---|---|
| clarification 후속 구현 | `src/hangul_core/unified_dialogue.py` |
| query 추출 수정·canonical helper | `src/hangul_core/seven_state_paraphrase.py` |
| E74 평가 | `src/hangul_core/e74_clarification_followup_eval.py` |
| E74 결과 | `results/hangul_core/e74_clarification_followup/summary.json` |
| 테스트 | `tests/test_hangul_core_seven_state_paraphrase.py` (전체154 passed) |

