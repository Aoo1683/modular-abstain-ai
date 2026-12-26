# HANGUL-CORE E72: 7상태 규칙군 4종의 한국어 변형 문장 파서

작성일: 2026-12-26 (KST), 새 목표 Round 69

## 0. 한 줄 결과

“장기적으로 자연어를 자연스럽게 처리 가능한 레벨까지”에 맞춰,
affine·D7·원자 프로그램·도구 조합의 **7상태 규칙 prompt**에 E38식
한국어 변형 문장 5종을 지원하는 추가 파서를 만들었다.

### E72 결과

| 검사 | 결과 |
|---|---:|
| 4 family × 20 tuple × 5 문형 parse round-trip | **400 / 400** |
| Unified 路由: 변형 prompt → 올바른 family | **20 / 20** |
| affine 변형 5종 정답 | 5 / 5 |
| D7 변형 5종 정답 | 5 / 5 |
| toolseq 변형 5종 정답 | 5 / 5 |
| program 변형 5종 | 5 / 5 `program_ambiguous`로 올바른 대화 진입 |

## 1. 구현

### seven_state_paraphrase.py

- 4 families: `affine`, `d7`, `program`, `toolseq`.
- 7-state 이름:
  - affine/program/toolseq → `영·일·이·삼·사·오·육`
  - D7 → `해·달·별·구름·비·눈·바람`
- family 감지:
  - `원자` → program; `도구`+`조합` → toolseq;
    `일차` → affine; `이동`+`반사` → d7.
- 파싱 가능한 문형:
  1. 표준 `예시:`+`질문:` arrow/comma
  2. `힌트: ... -> ... / ...`, `질문: ... 뭐예요?`
  3. 번호 매김 `1. A ⇒ B` + `예제:`
  4. 문장형 “A은 B가 돼요.” (E38식)
  5. 산문형 “A 다음에는 B; … 그럼 Q 다음은 무엇일까요?”
- 숫자 상태 이름 `일·이` 등은 한글 경계·조사 lookahead로 보호해
  `일차`, `이동`, `반사` 같은 단어 안 글자를 state로 오인하지 않음.
- query: demo span을 제거한 뒤 남은 마지막 state mention (E38과 같은 원리).
- `canonicalize_paraphrase(text)` → `(family, canonical_prompt)`.
  기존 `make_*_prompt`로 정규화해 각 대화 관리자가 canonical prompt를 처리.
- `paraphrase_variants(family, before, after, query)` → 5 변형 prompt.

### unified_dialogue.py

- `handle`에서 우선 `canonicalize_paraphrase(text)` 시도.
  - 인식되면 family route + canonical prompt로 각 대화에 전달.
  - 아니면 기존 `_route`(고정 템플릿·pending 등) 사용.
- pending 중 새 변형 prompt가 와도 canonical route가 우선이므로 오라우팅 방지.
- 기존 고정 문형·pending arrow 후속·help/reset은 그대로.

## 2. 검증

`src/hangul_core/e72_seven_state_paraphrase_eval.py`
→ `results/hangul_core/e72_seven_state_paraphrase/summary.json`:

- random 4 families×20 tuple×5 variants = 400/400 parse roundtrip.
- Unified route: family당 하나의 valid example ×5 variants = 20/20 active family.
- affine `x+1` 변형 5종 affine_solved 정답(삼)5/5.
- D7 shift+1 변형 5종 d7_consensus_solved 정답(구름)5/5.
- toolseq `seq_add1→seq_mul2` 변형 5종 tool_sequence_solved 정답5/5.
- program target 변형 5종 program_ambiguous(정상 probe 대기)5/5.
- 새 테스트2개 추가 → 전체 **150 passed**.

## 3. 해석

- 지금까지 고정 형식만 받던 4개 7-state 대화에 한국어 문형 변형을 허용.
- 숫자 상태 이름의 일반 단어 오인은 boundary guard로 피함.
- “문장형·번호형·산문형 질문” 등 E38의 변형 패턴을 affine·D7·원자
  프로그램·도구 조합으로 확장한 것.
- 여전히 사전에 정해진 5문형과 state 이름 목록에 기반한 규칙 파서이며
  자유 한국어 일반 이해는 아니다.

## 4. 한계

- 일반 자연어 자유 생성/이해가 아님; 4 family×5 template에 한정된 regex 파서.
- state 이름이 single syllable numeric(영·일·…)인 점 때문에 완전히 잘못된
  분리(예: 조사 없는 나열, 띄어쓰기 오류)는 여전히 실패 가능.
  boundary guard가 통과한 400 문형만 검증함.
- D7/program/toolseq의 변형 문장은 valid examples 5개씩만 대화 정답 확인;
  20 tuple roundtrip은 parse만 확인(함수 적합성 무관).
- family detection은 키워드 기반이라 “일차적으로 …” 같은 문장을 affine로
  오인 가능하나 해당 도메인 prompt에선 상태 pattern/before 결합으로 완화.
- 새 변형은 모두 추가 front-end이며 core·검증·도구 trace 정책을 바꾸지 않음.
- 전체150 tests.

## 5. 산출물

| 내용 | 경로 |
|---|---|
| 7상태 변형 파서 | `src/hangul_core/seven_state_paraphrase.py` |
| Unified canonicalization | `src/hangul_core/unified_dialogue.py` |
| E72 평가 | `src/hangul_core/e72_seven_state_paraphrase_eval.py` |
| E72 결과 | `results/hangul_core/e72_seven_state_paraphrase/summary.json` |
| 테스트 | `tests/test_hangul_core_seven_state_paraphrase.py` (전체150 passed) |
