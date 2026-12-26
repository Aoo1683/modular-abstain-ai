# HANGUL-CORE E19: 증거 게이트를 대화에 연결한 능동 예시 요청

작성일: 2026-12-26 (KST), 새 목표 Round 18

## 0. 한 줄 결과

E18의 증거 게이트를 `LimitedDialogueManager`에 연결했다. 이제 예시가 하나뿐인
“숨은 규칙” 질문을 받으면:

1. 코어가 가능한 규칙 후보들을 계산하고
2. “후보가 둘입니다. 예를 들어 ‘파랑 다음에는 무엇이 되는지’ 알려주세요”라고
   **어떤 추가 예시가 도움이 되는지 능동적으로 질문**하며,
3. 사용자가 `파랑→노랑`처럼 예시를 보태면 그 문맥을 이어받아 규칙을 좁히고
   원래 질문에 답한다.
4. 상반되는 예시는 거부하고 이전 증거를 유지한다. `초기화`는 대기 문맥을 지운다.

스크립트 검사 **12/12 통과**. 기존 E13 대화 65/65(분류기 없음·있음 둘 다),
E14 의도 통합 11/11도 유지된다.

## 1. 대화 흐름 예

```text
사용자: 숨은 규칙을 예시로 알려줄게.
        예시1: 빨강→파랑
        질문: 노랑에 이 규칙을 1번 적용하면?
도우미: 예시만으로는 숨은 규칙을 하나로 정할 수 없습니다.
        가능한 규칙은 '다음 색으로' / '빨강과 파랑을 맞바꿔'입니다.
        예시를 하나 더 주세요. 예를 들어 '파랑 다음에는 무엇이 되는지' 알려주세요.

사용자: 파랑→노랑
도우미: 예시가 숨은 규칙을 하나로 정합니다: '다음 색으로'.
        질문의 답은 '빨강'입니다.
```

다른 두 번째 예시 `파랑→빨강`을 주면 `빨강과 파랑을 맞바꿔` 규칙으로 좁혀지며
질문 답은 `노랑`이 된다. 두 경로 모두 통과했다.

일관되지 않는 `파랑→파랑` 예시를 주면:

```text
도우미: 추가하신 예시는 지금까지의 후보 규칙과 맞지 않습니다.
        … 확정할 수 없습니다. … 이전 예시들은 그대로 기억하고 있습니다.
```

그 뒤 올바른 예시를 보내면 처음의 대기 문맥을 이용해 정상적으로 답한다.

## 2. 구현

`src/hangul_core/dialogue.py`:

- `DialogueTurn`에 `pending_induction` 표시, `PendingInduction(task, demo_before,
  demo_after, query_start, repeats)` 대화 메모리.
- `_parse_induction_initial`: “숨은 규칙”/“질문:”이 있는 고정 템플릿을
  color_rewrite·number_mod10 지식 중 하나로 파싱.
- `_parse_followup_demo`: `예시2: 파랑→노랑` 또는 `파랑→노랑`을 현재 과제의
  상태 이름으로 읽음.
- `_induction_turn`: 코어 1-step logit에서 `rule_evidence`를 계산.
  - decided: 선택된 후보를 질의 시작 상태에 반복 적용한 뒤 규칙 이름과 답
    (`<생각>` 대신 대화 응답에는 상태 추이 문자열)을 제시.
  - ambiguous: 후보 이름을 나열하고 `discriminating_demo_states`로 후보들의
    예측이 갈리는 입력 상태를 골라 예시 요청.
  - inconsistent: 후보 없음/모순 응답, **이전 pending 문맥 유지**.
- `_handle` 맨 앞에서 pending induction의 추가 예시를 최우선 처리;
  `초기화` 때 `pending_induction=None`.
- `_help_text`에 규칙 추론 예시 안내 추가.

## 3. 검증

`src/hangul_core/e19_induction_dialogue_eval.py` — 12검사:

- 1-demo 모호한 색 prompt → 후보 둘·추가 예시 요청·pending 유지
- `파랑→노랑` → 다음 색 규칙, 답 `빨강`; 이후 “왜?” 설명
- 대안 `파랑→빨강` → swap 규칙, 답 `노랑`
- 모순 `파랑→파랑` → 거부·이전 pending 유지 → 이후 올바른 예시로 회복
- 깨끗한 2-demo color/number → 바로 decided·정답
- number 1-demo → 숫자 연산 차이는 한 예시로도 유일하게 결정(답 일치)
- `초기화`가 pending induction 삭제; 이후 예시가 이전 문맥에 붙지 않음

회귀 확인:

- E13 고정 대화 65검사: **65/65** (분류기 없음·있음 둘 다)
- E14 의도 통합 11문장: 규칙 단독 1/11, 학습+규칙 **11/11**
- 전체 pytest: **89 passed**

## 4. 한계

- 고정된 규칙 추론 템플릿(색·숫자)에서만 작동하며 후속 예시도
  `상태→상태` 정도의 단순 형식만 받는다.
- 아직 **학습된 대화모델이 아니다.** 대화 상태·라우팅은 결정론적이며
  선택적으로 학습 의도 분류기를 붙일 수 있을 뿐이다.
- 증거 게이트는 코어 hard-argmax 일치 여부를 사용한다. 확률 보정·노이즈
  가능도·오염 예시를 스스로 수정하지는 않는다. 모순 후에는 이전 문맥만 유지.
- “예시 더 주세요”라는 질문은 하나의 판별 상태만 제안한다. 여러 예시를
  체계적으로 능동 선택(정보량 최대화)하는 정책은 아니다.
- ex) “왜?” 응답은 템플릿이고, 후보 간 확률 차이·불확실성의 수치를
  사용자에게 설명하지는 않는다.
- E15 wide seed2·미학습 규칙 귀납·확률 보정은 아직이다.

## 5. 다음 라운드

1. **능동 증거 선택**: 후보 집합에서 정보량이 가장 큰 예시·질문을 골라
   요청(현재는 첫 판별 상태 하나).
2. **noise-robust belief**: hard vote·혼합 가능도·신뢰도 보정.
3. 처음 보는 새 규칙 귀납; wide seed2·E6 재정렬 결합.
4. learned 응답 실현기(현재는 템플릿).

## 6. 재현 명령

```powershell
cd C:\looped
.venv-rocm\Scripts\python.exe -m hangul_core.e19_induction_dialogue_eval
.venv-rocm\Scripts\python.exe -m hangul_core.e13_dialogue_eval
.venv-rocm\Scripts\python.exe -m pytest -q
```

## 7. 산출물

| 내용 | 경로 |
|---|---|
| 증거 게이트 대화 통합 | `src/hangul_core/dialogue.py` (`PendingInduction`, `_induction_turn`) |
| E19 스크립트 평가 | `src/hangul_core/e19_induction_dialogue_eval.py` |
| E19 결과 | `results/hangul_core/e19_induction_dialogue/summary.json` |
| 기존 E18 게이트·평가 | `docs/HANGUL_CORE_E18_REPORT.md`, `results/hangul_core/e18_overinference/summary.json` |
| 전체 테스트 | 89 passed |
