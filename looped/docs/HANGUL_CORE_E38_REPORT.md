# HANGUL-CORE E38: 한국어 순열 프롬프트 표현 변형 — 유연 파서

작성일: 2026-12-26 (KST), 새 목표 Round 36

## 0. 한 줄 결과

지금까지 순열 귀납은 `예시: 빨강→파랑` 같은 고정 문장틀만 읽었다.
E38에서는 **한국어 표현 변형**을 읽는 유연 파서를 추가했다.

- 화살표 변형: `→`, `->`, `=>`, `⇒`
- 문장형: `빨강은 파랑이 돼요.`, `파랑은 노랑이 됩니다.`,
  `빨강은 파랑으로 가요.`
- 번호 예시: `예시1: 빨강=>파랑`
- 구분자 변형: 쉼표·줄바꿈·세미콜론·슬래시
- 질문 변형: `질문: 보라 다음은?`, `그럼 보라는?`, `그렇다면 보라 다음엔 뭐가 될까요?`

### 결과

n=5·n=6 held-out에서 각 200표본 × 5개 변형 템플릿:

| 변형 | parse rate | 토큰 왕복 | 대화 정답 |
|---|---:|---:|---:|
| ASCII 화살표 + 세미콜론 | 100% | 100% | 100% |
| 문장형 “~은 ~이 돼요” | 100% | 100% | 100% |
| 번호 예시 + `=>` | 100% | 100% | 100% |
| 슬래시 구분 + 화살표 | 100% | 100% | 100% |
| 산문형 질문 | 100% | 100% | 100% |

- 통합 라우터도 산문형 prompt를 korean으로 보내 `permutation_solved` 정답.
- 문장형 부분증거 prompt도 ambiguous + pending으로 인식.
- 기존 E31(완전증거)·E34(부분증거)·E35(통합 라우팅)는 모두 회귀 통과.

## 1. 구현

### `korean_permutation_paraphrase.py`

- `parse_flexible_korean_prompt(text) -> (n_states, KoreanInductionPrompt)`.
- 예시 쌍 찾기:
  - 화살표 정규식 `(상태) (→|->|=>|⇒) (상태)`
  - 문장 정규식 `(상태)(은/는/이/가) (상태)(이/가/으로/로)? (돼요|돼|됩니다|된다|되었어요|가요|간다|가)`
- 찾은 예시 span을 공백으로 지운 뒤, 남은 텍스트의 **마지막 상태 이름**을 질문 상태로
  사용한다.
- 상태 수는 `상태 수: n` 줄이 있으면 그 값, 없으면 예시 쌍 개수+1과 등장 state
  최대 id+1 중 큰 값.
- 기존 `KoreanInductionPrompt` token 형식으로 정규화 — 코어·확률분포는 그대로.
- `looks_like_korean_permutation_prompt(text)`로 모듈 라우팅 판별.
- E19 “숨은 규칙” prompt는 제외.

### 기존 대화와의 연결

- `KoreanInductionDialogue._answer_prompt`: `parse_flexible_korean_prompt`로
  읽고, 완전증거면 같은 template로 정규화한 prompt를 Transformer 한국어
  시스템에 전달. 부분증거는 기존 `analyze_partial_permutation` 경로 유지.
- `KoreanInductionDialogue._handle`: 유연 파서가 인식한 prompt를 처리.
- `UnifiedDialogueManager._is_perm_prompt`: 유연 파서 결과를 사용해 새 표현도
  korean 대화로 라우팅.

## 2. 평가 — E38

`src/hangul_core/e38_korean_paraphrase_eval.py`:

- n=5 held-out 14,400에서 200개, n=6 held-out 4,320에서 200개를 같은 seed로
  샘플링.
- 5개 변형 템플릿 각각에 대해 파싱 성공·원래 토큰과 동일·대화 최종 정답 확인.
- 추가: 산문형 prompt 하나를 통합 라우터로, 문장형 부분증거 prompt 하나를
  `KoreanInductionDialogue`로 시험.

## 3. 해석

- 이제 “고정 문장틀”이라는 명시적 한계를 일부 줄였다. 다른 화살표·문장형·
  번호 예시·산문형 질문에서 같은 추론 코어로 답이 유지된다.
- 이는 **언어 표면의 일반화**이며 추론코어의 새로운 수학적 귀납 성능은 아니다.
  정규화된 토큰이 같기 때문에 정답도 같다.
- 자연스러운 표현에 더 가까워졌지만 여전히 템플릿 기반이다. 학습된 한국어
  파서/LLM이 아니라 정규식·휴리스틱 기반 파서.

## 4. 한계

- 평가한 5개 변형은 우리가 설계한 템플릿이다. 임의의 자유 한국어·오타·
  구어체·중첩문·부정·복수 규칙·상태 이름 일반화는 미지원.
- 문장형 패턴은 동사/조사 일부만 커버한다. 자연스러운 다양성을 대표하지 않는다.
- 질문 상태를 “마지막에 남은 상태 이름”으로 판단하는 휴리스틱. 질문 뒤에 상태
  이름이 다른 맥락으로 등장하면 오류 가능.
- 상태 이름은 5·6개 색 이름으로 고정. 상태 수 자동 추론은 부분증거 n=6에서는
  예시 수로 n=5와 구별할 수 없어 여전히 `상태 수: n` 줄이 필요.
- E38은 기존 Transformer 출력의 정답률이 아니라 **파서·라우팅 변형**을
  측정한 것이다. D₇·affine의 근원적 귀납 불안정성은 해결되지 않았다.
- 전체 테스트 111 passed (변형 파서 테스트 2개 추가).

## 5. 다음 라운드

1. **자유 문장 파싱 일반화**: 더 많은 표현/오타/어순, 상태 이름 바꿔치기.
2. 합의 게이트의 validation 기반 threshold 선택·runtime 통합.
3. D₇/affine 안정성·curriculum 계속.
4. n5/n6 seed ensemble의 대화 연결.

## 6. 재현 명령

```powershell
cd C:\looped
.venv-rocm\Scripts\python.exe -m hangul_core.e38_korean_paraphrase_eval
.venv-rocm\Scripts\python.exe -m pytest -q
```

## 7. 산출물

| 내용 | 경로 |
|---|---|
| 유연 한국어 파서 | `src/hangul_core/korean_permutation_paraphrase.py` |
| E38 평가 | `src/hangul_core/e38_korean_paraphrase_eval.py` |
| E38 결과 | `results/hangul_core/e38_korean_paraphrase/summary.json` |
| 테스트 | `tests/test_hangul_core_korean_paraphrase.py` (전체 111 passed) |

