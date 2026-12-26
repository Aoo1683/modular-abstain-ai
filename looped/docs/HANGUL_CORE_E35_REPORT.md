# HANGUL-CORE E35: 두 한국어 대화 표면을 연결하는 통합 라우터

작성일: 2026-12-26 (KST), 새 목표 Round 33

## 0. 한 줄 결과

지금까지 두 개로 나뉘어 있던 한국어 대화 관리자를 하나의
`UnifiedDialogueManager`로 연결했다.

- `LimitedDialogueManager`: 색 규칙·상자·문 조건·수 연산·괄호 깊이 5과제,
  퀴즈, 기존 E19 “숨은 규칙” 유도 대화
- `KoreanInductionDialogue`: E31/E34 n=5·n=6 순열 규칙 귀납, 완전증거/부분증거

통합 라우터 스크립트 검사 **13/13 통과**. 기존 main task·퀴즈·E19 유도
프롬프트가 방해받지 않고, 순열 n=5·n=6·부분증거 후속 관찰은 올바른 대화로
라우팅됐다. 통합 리셋·통합 도움말도 작동.

## 1. 구현 — `src/hangul_core/unified_dialogue.py`

### `UnifiedDialogueManager`

- `main`: 전체 과제 대화 매니저
- `korean`: 순열 귀납 대화 매니저
- `active`: 직전에 답한 표면 (`"main"` / `"korean"` / None)
- `history`: 통합 사용자/도우미 메시지 로그

### 라우팅 규칙

1. “도와줘” → 두 대화의 도움말을 합쳐 보여줌.
2. “초기화” → **두 대화 모두 리셋**, active None.
3. 순열 프롬프트 (다음 중 하나):
   - `상태 수` + 예시·질문·화살표가 있는 부분증거 prompt
   - `규칙을 예시로 알려줄게`가 있고 `숨은 규칙`이 아닌 완전증거 prompt
   → `KoreanInductionDialogue`.
4. `KoreanInductionDialogue.pending_partial`이 있고 메시지에 화살표가
   있거나 “왜?” 같은 후속이면 → KoreanInductionDialogue.
5. active가 korean이고 “왜?”, “답만”, “다시 풀어줘”, “반복” 등 후속이면 →
   KoreanInductionDialogue.
6. 그 밖에는 main(`LimitedDialogueManager`)으로.

추가로 E19의 `숨은 규칙을 예시로 알려줄게...` 유도 prompt는 “숨은 규칙”을
가지므로 위 3의 순열 조건에서 제외해 main의 기존 유도 흐름으로 간다.

## 2. 검증 — 13개 스크립트 검사

`src/hangul_core/e35_unified_dialogue_eval.py`
→ `results/hangul_core/e35_unified_dialogue/summary.json`:

| 검사 | 결과 |
|---|---:|
| main 색 규칙 prompt → main solve | 통과 |
| main “왜?” → main explain | 통과 |
| main “답만 말해줘” → main repeat_answer | 통과 |
| n=5 한국어 순열 prompt → korean solve | 통과 |
| korean “왜?” → korean explain (main 아님) | 통과 |
| n=6 한국어 순열 prompt → korean solve | 통과 |
| 부분증거 prompt → korean ambiguous, pending 생성 | 통과 |
| 부분증거 후 관찰 `초록→초록` → korean solve·정답 | 통과 |
| E19 “숨은 규칙” 유도 prompt → main (오라우팅 방지) | 통과 |
| 통합 “초기화” → 두 관리자의 last/pending 소거 | 통과 |
| main “색 규칙 문제 내줘” → quiz | 통과 |
| main “모르겠어” → reveal_quiz | 통과 |
| “도와줘” → 두 대화 도움말이 모두 포함 | 통과 |

## 3. 의미

- 이제 사용자는 하나의 한국어 진입점에서 **기존 5개 상태추론 과제, 퀴즈,
  기존 규칙 유도 대화, n=5/n=6 순열 귀납, 부분증거 추가질문**을 자연스러운
  (고정 템플릿 범위 내) 흐름으로 오갈 수 있다.
- 모듈은 여전히 분리돼 있다: 라우터는 **텍스트·상태 기반 결정론적 라우팅**만
  담당하고, 각 모듈의 파서·추론·실현·게이트는 독립적으로 유지.
- E19와 E31/E34의 두 가지 “유도” 대화가 공존하면서 라우팅 충돌을 피함.
- 통합 “도와줘”와 “초기화”는 두 표면을 함께 다룸.

## 4. 한계

- **학습된 라우터가 아니다.** 고정 키워드·현재 상태 기반 규칙.
  `LimitedDialogueManager` 내부의 선택적 학습 의도 분류기는 여전히 main에만 쓰임.
- 한국어 자유 문장·오타·다양한 어순은 지원하지 않음. 라우팅 키워드도
  고정(“왜”, “답만”, “초기화” 등).
- main의 pending quiz와 korean의 pending partial이 동시에 존재할 수 있지만
  라우팅·우선순위·복구 흐름을 체계적으로 테스트하지 않았다.
- “모르겠어”처럼 애매한 말이 pending_partial 중에 오면 main으로 갈 수 있음.
  사용자에게 “지금 어떤 대화인지” 명시적으로 묻지 않는다.
- 통합 프롬프트 언어는 주로 한국어지만, 상태 이름·템플릿은 각 모듈의 고정
  목록에 의존.
- 통합 13검사는 스크립트 기반 기능 검사이며 통계적 사용자 평가가 아니다.
- 전체 테스트 108 passed (통합 대화 테스트 2개 추가).

## 5. 다음 라운드

1. 라우터의 모호한 발화 처리: “지금 어떤 대화 중이야?”, 선택지 제시,
   사용자 확인 요청. pending quiz/partial 동시 상태 테스트.
2. **한국어 표면 변형**: 자유 문장·다른 어순·축약형으로 파서 일반화.
3. confidence/seed 앙상블·불일치 보류.
4. D₇·affine의 validation 기반 early stopping·안정성 연구.

## 6. 재현 명령

```powershell
cd C:\looped
.venv-rocm\Scripts\python.exe -m hangul_core.e35_unified_dialogue_eval
.venv-rocm\Scripts\python.exe -m pytest -q
```

## 7. 산출물

| 내용 | 경로 |
|---|---|
| 통합 대화 라우터 | `src/hangul_core/unified_dialogue.py` |
| E35 검사 | `src/hangul_core/e35_unified_dialogue_eval.py` |
| E35 결과 | `results/hangul_core/e35_unified_dialogue/summary.json` |
| 테스트 | `tests/test_hangul_core_unified_dialogue.py` (전체 108 passed) |

