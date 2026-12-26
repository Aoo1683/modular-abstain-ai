# HANGUL-CORE E56: 전체-evidence 순열 신경답 검증·fallback + 전체 trace 병합

작성일: 2026-12-26 (KST), 새 목표 Round 54

## 0. 한 줄 결과

E55에서 남긴 두 문제를 처리했다.

1. 전체-evidence(n−1 예시)에서 신경 코어가 답한 경우에도
   `permutation_candidate_search`로 검증하는 경로 추가.
   신경답이 `ok=False`·불일치·후보 ambiguous이면 후보열거/pending으로 전환.
2. Unified의 tool trace가 대화의 마지막 event만 복사하던 문제 수정 →
   대화의 새 event 전부를 누적 병합.

### E56 결과

| 검사 | 결과 |
|---|---:|
| n5 full-evidence (n−1 예시) 200표본 | permutation_solved·정답 **200/200** |
| n6 full-evidence 200표본 | permutation_solved·정답 **200/200** |
| full-evidence 각 표본의 candidate verification event | 각 1건 (총400) |
| 가짜 신경 ok=False 주입 → fallback | **정답(파랑)** permutation_solved |
| 가짜 신경 ok=True 오답 주입 → 후보열거 교정 | **정답(파랑)** permutation_solved |
| trace 전체 병합 후 E55 재실행 Unified.tool_events | **1,200** (800→정정) |

전체 테스트 **130 passed**.

## 1. 구현

### 전체-evidence 검증 — korean_induction_dialogue.py `_answer_prompt`

- neural `ans = systems[n].answer(canonical)` 후, `self.tools`가 있으면
  `self._partial_status(n, demo_before, demo_after, query)` 실행(
  `permutation_candidate_search` ToolCall).
- tool status:
  - `inconsistent`: answer=None `permutation_inconsistent`.
  - `ambiguous` 또는 `not ans.ok`: `_partial_answer`로 후보열거/추가 probe 경로.
  - `decided`: exact_id 검사.
    - `exact_id == ans.answer_id`: 정상 neural `permutation_solved`.
    - `exact_id != ans.answer_id`: 신경답을 반복하지 않고
      `_partial_answer`로 후보열거 확정답.
- tools가 없는 단독 대화는 기존 신경 경로 그대로(호환).

### 전체 trace 누적 — unified_dialogue.py `_adopt_dialogue_tool_trace`

- 이전: 대화 `tool_events`의 마지막 event 1개만 Unified로 append.
- 수정: Unified에 아직 없는 event를 id 기준으로 **전부 append**.
- E55 재실행: n5·n6 각200표본, 초기1 + 후속2(관찰 검증 + `_partial_answer` 분석)
  = 표본당3 event → Unified.tool_events **1,200**.
  (이전 E55 보고서의 800은 마지막 event만 채택하던 수치이며 정정함.)

## 2. 검증

`src/hangul_core/e56_full_evidence_verification_eval.py`
→ `results/hangul_core/e56_full_evidence_verification/summary.json`:

- n5: {'n':200,'solved':200,'correct':200,'verification_tool_events':200}
- n6: 같은 결과.
- `neural_fail_fallback`: intent permutation_solved, answer 파랑, ok True.
- `neural_wrong_fallback`: intent permutation_solved, answer 파랑, ok True,
  expected 파랑.
- 새 테스트2개 추가:
  - full n5 prompt가 candidate tool로 검증됨(u.last_tool_call).
  - fake `_FailSystem.answer → ok=False`에서도 정답 fallback.
- 전체 **130 passed**.

## 3. 해석

- E55까지 “전체-evidence neural 경로는 도구 미경유”라는 한계가 있었다.
  이제 Unified에서는 **신경답 자체도 후보열거로 검증**한다.
- 신경답이 틀렸거나 검증을 실패하면 “헛소리”를 반복하지 않고
  후보열거 정답(또는 추가 probe)으로 전환한다.
- E49 D7의 “합의→후보열거 fallback”, E47 affine의 “후보열거”, E56 순열의
  “신경답 검증→후보열거 fallback”이 하나의 철학으로 통일됨.
- trace도 대화의 모든 후보검색 event를 보존해 디버깅·평가 근거가 완전해짐.

## 4. 한계

- E31/E56 실제 full-evidence 시험 표본에서는 신경답이 전부 정답이라
  fallback 발동은 **가짜 신경 시스템 주입**으로만 검증했다.
  자연 발생 오류·저신뢰 샘플이 없어 실제 fallback 빈도는 0.
- `ans.confidence`는 검증·fallback 트리거에 사용하지 않았다(현재 신경
  `ok`와 후보열거 일치 여부만).
- 도구 검증은 Unified(tools 주입) 경로만; 단독 KoreanInductionDialogue는
  기존 neural direct 경로 그대로.
- full-evidence마다 candidate verification tool이 추가로 호출되어
  호출 비용·tool event가 증가.
- Trace event 병합은 in-memory id 기반; 영속 로그·순서 timestamp 없음.
- 전체 테스트130 passed.

## 5. 다음 라운드

1. 신경 confidence/불확실성 기반 도구 선택·fallback 트리거.
2. 한국어 자유 표현 변형을 affine·D7로 확장.
3. tool trace 스키마 정규화·영속 로그·CLI 요약.
4. 5과제 main에서도 neural 답과 exact tool의 교차검증.

## 6. 산출물

| 내용 | 경로 |
|---|---|
| full-evidence 검증·fallback | `src/hangul_core/korean_induction_dialogue.py` |
| trace 전체 누적 병합 | `src/hangul_core/unified_dialogue.py` |
| E56 평가 | `src/hangul_core/e56_full_evidence_verification_eval.py` |
| E56 결과 | `results/hangul_core/e56_full_evidence_verification/summary.json` |
| 테스트 | `tests/test_hangul_core_unified_dialogue.py` (전체130 passed) |

