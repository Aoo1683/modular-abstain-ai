# HANGUL-CORE E31: n=5·n=6 한국어 순열 귀납 대화 관리자

작성일: 2026-12-26 (KST), 새 목표 Round 29

## 0. 한 줄 결과

E24의 한국어 표면 wrapper를 n=6까지 일반화하고, **한국어 규칙 귀납 대화
관리자** `KoreanInductionDialogue`를 추가했다.

- n=5 한국어 held-out surface: 14,400예시 **100%**
- n=6 한국어 held-out surface: 4,320예시 **100%** (상태 이름에 `하양` 추가)
- n=6 한국어 prompt 파서 토큰 왕복 100%
- 대화 스크립트 검사 **10/10**
- “왜?”, “답만”, “다시 풀어줘”, “초기화”, 도움말, 불일치 보류가 작동
- 전체 테스트 **101 passed**

이번 라운드는 모델의 새 성능 향상보다 **검증된 n=5·n=6 한국어 규칙 귀납
코어를 실제 대화 루틴으로 연결**한 통합 작업이다.

## 1. 구현

### 1.1 한국어 표면 일반화
`src/hangul_core/korean_permutation_induction.py`:

- `STATE_NAMES_BY_N`/`state_names_for(n)`:
  - n=5: 빨강·파랑·노랑·초록·보라
  - n=6: 위 5개 + **하양**
- `make_korean_prompt`, `prompt_from_tokens`, `parse_korean_prompt`에 선택적
  `state_names` 지원.
- `KoreanPermutationInductionSystem`이 model의 `n_states`에 맞는 이름을
  사용하고 n=5·n=6 모두 같은 방식으로 동작.
- n=5 기존 동작/테스트는 유지.

### 1.2 대화 관리자
`src/hangul_core/korean_induction_dialogue.py`:

- `KoreanInductionDialogue.from_checkpoints()`가 E23 n=5 seed0와 E25 n=6
  seed0 체크포인트를 로드.
- 예시/질문이 포함된 한국어 프롬프트를 받으면 예시 쌍 개수로 n=5/6을 판별,
  파서→Transformer 코어→한국어 `<생각>…</생각><답>…</답>` 응답.
- `DialogueTurn` 재사용:
  - `permutation_solved`
  - `permutation_inconsistent`: 로컬 일관성 실패 시 답을 None으로 두고 보류
  - `explain` (“왜?”), `repeat_answer` (“답만”), `repeat_solution`
    (“다시 풀어줘”), `reset` (“초기화”), `help`, `no_context`, `unsupported`
- `history`, `last` 추론 답 문맥 보존.
- 프롬프트의 예시 쌍 개수로 n=5(4쌍)·n=6(5쌍)을 구분.

## 2. 실증 — 대화 예시

```text
사용자: 규칙을 예시로 알려줄게.
        예시: 초록→파랑, 파랑→초록, 노랑→보라, 하양→노랑, 보라→하양
        질문: 빨강 다음은?

도우미: <생각>예시 다섯 쌍으로 미루어 질문 상태 빨강의 다음 상태는 빨강입니다.</생각><답>빨강</답>

사용자: 왜?
도우미: 생각: 예시 다섯 쌍으로 미루어 질문 상태 빨강의 다음 상태는 빨강입니다.
        답: 빨강
```

## 3. E31 검사 결과

`src/hangul_core/e31_korean_induction_dialogue_eval.py`
→ `results/hangul_core/e31_korean_induction_dialogue/summary.json`:

| 검사 | 결과 |
|---|---:|
| n=5 한국어 surface (E24 test 14,400) | **100%** |
| n=6 한국어 surface (E25 test 4,320) | **100%** |
| n=6 한국어 prompt parser 왕복 | 100% |
| 대화 스크립트 검사 | **10/10** |

대화 검사 내용:

- n=5 프롬프트 → `<생각>/<답>` 응답, 정답 일치
- “왜?” → 마지막 thought/answer 설명
- “답만” → 답만 반복
- “다시 풀어줘” → 전체 풀이 반복
- “도와줘” → 형식 안내
- n=6 프롬프트 → n=6 task 표시, 정답 일치
- n=6 “왜?” → “다섯 쌍” 문맥 설명
- “초기화” 뒤 “왜?” → no_context
- 지원하지 않는 발화 → unsupported
- 같은 입력에 출력이 충돌하는 예시 → `permutation_inconsistent`, 답 없음

## 4. 한계

- 대화 관리자는 **결정론적 상태 머신**이다. 학습된 의도 분류기를 쓰지 않으며
  `LimitedDialogueManager`와 아직 별개다(하나의 통합 대화 매니저가 아님).
- 한국어 프롬프트는 **고정 템플릿 1종**만 받는다. 자유 문장·오타·다른 어순·
  축약·“예시를 하나 더” 같은 부분 발화는 지원하지 않는다.
- 상태 이름은 5개/6개 색 이름으로 고정. n=7 이상, 다른 기호·이름은 미지원.
- **생각 문장은 템플릿**이다. 모델이 자연어 설명을 생성한 것은 아니다.
- 불일치 보류는 예시 기반 국소 일치 검사에 기반한다. n−1 예시가 서로 다른
  입력·출력인 경우를 가정하며, 완전한 일반 검증기가 아니다.
- n=6/n=5 성능은 이 고정 템플릿·같은 held-out test의 수치다. 자유로운 한국어
  일반화 또는 실제 사용자 대화 성능을 뜻하지 않는다.
- n=4 모델 대화는 지원하지 않으며, n=5·6 체크포인트는 seed0 하나만 로드한다.
  seed 앙상블·확신도 기반 보류는 없다.
- E30의 D₇·affine 안정성 문제는 여전히 해결되지 않았다.

## 5. 다음 라운드

1. 기존 `LimitedDialogueManager`와 이 규칙 귀납 대화를 **하나의 대화 매니저**로
   통합(의도 라우팅).
2. n=5/n=6의 seed 여러 개 앙상블·confidence·불일치 시 추가 예시 요청.
3. 한국어 표면 변형(다른 문장틀·어순)으로 파서 일반화.
4. D₇·affine의 validation 기반 early stopping·안정성 연구 계속.

## 6. 재현 명령

```powershell
cd C:\looped
.venv-rocm\Scripts\python.exe -m hangul_core.e31_korean_induction_dialogue_eval
.venv-rocm\Scripts\python.exe -m pytest -q
```

## 7. 산출물

| 내용 | 경로 |
|---|---|
| n=5·6 한국어 wrapper | `src/hangul_core/korean_permutation_induction.py` |
| 한국어 귀납 대화 관리자 | `src/hangul_core/korean_induction_dialogue.py` |
| E31 대화 평가 | `src/hangul_core/e31_korean_induction_dialogue_eval.py` |
| E31 결과 | `results/hangul_core/e31_korean_induction_dialogue/summary.json` |
| 테스트 | `tests/test_hangul_core_korean_induction_dialogue.py` (전체 101 passed) |
