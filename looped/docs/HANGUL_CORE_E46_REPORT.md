# HANGUL-CORE E46: 검증 실패 시 “모르겠습니다” — 통합 대화의 정직한 보류

작성일: 2026-12-26 (KST), 새 목표 Round 44

## 0. 새 지침과 문제 발견

새 목표 핵심:

> “추론코어가 헛소리를 만들지 않고 모를 때는 모른다고 확실히 말할 수 있게 할 것.”

점검 결과 기존 `LimitedDialogueManager`의 주 과제 풀이는 `answer.ok == False`
여도:

- intent `solve`로 응답하고
- `DialogueTurn.answer`에 미검증 후보 답을 담고
- 본문에는 “검증: 통과하지 못했습니다”라고 적는 구조였다.

즉 “틀렸다고 표시는 하지만 답은 제시”하는 상태였다. 이번 E46은 이걸
**미검증 답을 확정 답으로 제시하지 않는 정책**으로 바꾸었다.

## 1. 변경 사항 — `dialogue.py`

### 검증 실패 시

- 새 `_abstain_solution(task, prompt, answer)`:
  - `DialogueTurn.intent = "verification_failed"`
  - `answer = None`, `ok = False`
  - reply: “검증을 통과하지 못해서 답을 확정할 수 없습니다. 지금은 모르겠습니다.”
    + 검토한 생각 시도 + 검증 실패 문제 + “확정된 답을 내지 않겠습니다.”
  - 내부 상태 `last_answer=None`, `last_ok=False`, `last_thought`는 기록.
- 주 과제 풀이 / “다시 풀어줘” 재풀이 둘 다 이 경로.
- 실패 뒤 “답만”은 `no_context` (확정 답이 없으므로); “왜?”는 마지막
  시도가 검증 실패였다고 설명.

### 퀴즈

- `_make_quiz`가 이전에는 검증 여부와 무관하게 랜덤 예시를 골랐다.
  이제 id_eval에서 최대30개를 표본으로 검증을 통과한 예시만 채택.
  하나도 통과하지 못하면 `quiz_unavailable`로 “모르겠습니다” 응답.
- 혹시 pending quiz의 `answer_ok`가 false면 정답 공개 대신
  `verification_failed`로 보류(정상 흐름에서는 발생하지 않음).

### 바뀌지 않은 것

- 검증에 통과한 정상 풀이·퀴즈·설명·의도 라우팅은 유지.
- E31/E34 n5/n6 순열 대화는 이미 로컬 불일치에서 `permutation_inconsistent`
  + 답 없음 정책을 사용 중.
- 부분증거는 유일해질 때만 답하고, 아니면 후보/probe 질문.

## 2. 검증

### E46 실제 OOD 실패 사례

`src/hangul_core/e46_honest_abstention_eval.py`:

기본 대화의 다섯 시스템으로 각 benchmark OOD 예시 전체를 확인:

| task | 검사 | 검증 통과 | 검증 실패 | 실패→verification_failed | 실패 answer=None |
|---|---:|---:|---:|---:|---:|
| color_rewrite | 192 | 192 | 0 | 0 | 0 |
| box_move | 192 | 192 | 0 | 0 | 0 |
| color_branch | 512 | 512 | 0 | 0 | 0 |
| number_mod10 | 640 | 640 | 0 | 0 | 0 |
| bracket_depth | 640 | 601 | **39** | **39** | **39** |
| **합계** | **2,176** | 2,137 | **39** | **39** | **39** |

- 검증 실패 39개 전부 `verification_failed`, `answer=None`, `ok=False`.
- 정상 2,137개는 기존 solve 경로 유지(E13 65/65, E35 13/13 회귀).
- E13 기존 65대화 검사·E35 통합13검사를 재실행해 모두 통과.
- 새 회귀 테스트: 강제 검증 실패 stub에서 `verification_failed`, 답 None,
  “모르겠습니다”·“확정할 수 없습니다” 문구, 답만→no_context, 왜?→실패 설명.

## 3. 해석

- “모른다고 말하기”는 단순한 문구가 아니라 **반환 필드(answer=None)와 의도
  (verification_failed)의 계약**으로 구현됐다. 다운스트림 라우터·UI는 이
  응답을 정답으로 재사용하지 않아야 한다.
- 이는 E32/E37/E39/E45의 보류·검증 철학을 주 대화 전체의 기본 규칙으로
  확장한 것.
- 검증기가 실패한 경우만 보류한다. 검증기가 **틀린 답을 통과시키는 경우**는
  여전히 막지 못한다(지식·검증기 품질 한계). n5/n6의 “일관된 거짓 전제”도
  같은 한계.
- 검증 실패라도 생각 시도를 보여주지만 “확정 답”으로 제시하지 않으므로
  사용자가 후보를 정답으로 오인하지 않도록 문구를 분리했다.

## 4. 한계

- 전체 OOD 실패는 bracket_depth 39개뿐(다른 기본 시스템은 이 표본에서 실패 0).
  더 어려운 프롬프트·약한 체크포인트에서는 동작을 추가 확인해야 한다.
- 대화의 `verification_failed`가 실제 UI에 어떻게 표시될지·후속 “왜?”·
  “다시 풀어줘” 흐름은 기본 테스트 수준만 확인.
- D₇·affine의 검증 없는/약한 모델에는 이 정책이 적용되지 않아 여전히
  gate·후보열거가 필요. 방법 은행을 통합 대화에 넣지 않은 상태.
- n=5/6 부분증거·시각화 등은 기존 상태.
- 전체 테스트 116 passed (새 정직 보류 테스트1개 추가).

## 5. 다음 라운드

1. **method bank 통합**: affine 후보열거·probe를 한국어 대화/CLI에 연결.
2. 검증기 실패·confidence 부족·seed 불일치를 모두 “모르겠음”으로 통일한
   uncertainty policy layer.
3. quiz 검증 필터 정식 평가.
4. D₇/affine 약한 모델의 게이트·보류를 대화로.

## 6. 산출물

| 내용 | 경로 |
|---|---|
| 정직 보류 정책 | `src/hangul_core/dialogue.py` (`_abstain_solution`, 검증 통과 퀴즈) |
| E46 평가 | `src/hangul_core/e46_honest_abstention_eval.py` |
| E46 결과 | `results/hangul_core/e46_honest_abstention/summary.json` |
| 테스트 | `tests/test_hangul_core_honest_abstention.py` (전체116 passed) |

