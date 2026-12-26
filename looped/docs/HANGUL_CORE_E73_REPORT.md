# HANGUL-CORE E73: 자연어 규칙 가족 오인 방지·모호한 family 되묻기

작성일: 2026-12-26 (KST), 새 목표 Round 70

## 0. 한 줄 결과

E72 변형 파서의 family 감지를 특정 문구 기반으로 강화하고, 한 prompt에
서로 다른 규칙 family 표지가 섞여 있으면 추측하지 않고
**`clarify_rule_family` · answer=None**으로 되묻도록 했다.

### E73 결과

| 검사 | 결과 |
|---|---:|
| 부정 대조 문장 8개의 기존 느슨한 규칙 오탐 | 5 |
| 새 특정 문구 기반 오탐 | **0** |
| family 혼합 prompt 12개 → `clarify_rule_family` | **12 / 12** |
| 위 12개 answer=None·ok=False | 12 / 12 |
| 단일 family 변형 라우팅 (E73 smoke) | 4 / 4 |
| E72 regression roundtrip / route | **400/400 · 20/20** |

## 1. 구현

### seven_state_paraphrase.py

- `detect_rule_families(text) -> tuple[str,...]` 추가:
  특정 표지들만 인식
  - affine: `일차 규칙`, `일차함수 규칙`, `일차 함수 규칙`, `일차함수`, `1차 규칙`, …
  - d7: `이동·반사 규칙`, `이동 반사 규칙`, `이동·반사`, `이동과 반사`, …
  - program: `원자 규칙`, `원자프로그램`, `원자 프로그램`, `원자연산 규칙`, …
  - toolseq: `도구 조합 규칙`, `도구조합 규칙`, `도구 조합`
- `detect_rule_family(text)`: families가 정확히1일 때만 그 family 반환,
  모호/0이면 None.
- 기존 느슨한 `"일차" in text`, `"이동" and "반사"` 제거 →
  “일차적으로”, “도구를 조합한다”, “원자 단위의 규칙” 등 오인 방지.

### unified_dialogue.py

- canonicalize가 None이면 `detect_rule_families(text)` 확인.
- 2개 이상 family이고 예시/예제/힌트/질문/화살표 등의 규칙 prompt 마커가
  있으면 route=`clarify`.
- 응답:
  “규칙 family가 여러 개로 보입니다(일차함수, 원자 프로그램). 어떤 규칙인지
  하나로 정해 주세요. 지금은 답을 확정할 수 없습니다.”
  intent=`clarify_rule_family`, answer=None, ok=False, active=`clarify`.
- 한 family만 혼재 없이 인식되면 기존 E72 roundtrip/route 그대로.

## 2. 검증

`src/hangul_core/e73_paraphrase_ambiguity_eval.py`
→ `results/hangul_core/e73_paraphrase_ambiguity/summary.json`:

- 부정 대조 8문장: old loose FP5 → new phrase FP0.
- permutations of4 families(2개씩): 12 mixed prompts; 모두 clarify intent,
  answerNone/okFalse.
- single-family variants:4/4 active family.
- E72 regression: roundtrip400/400, route20/20.
- 새 테스트2개 → 전체 **152 passed**.

## 3. 해석

- “자연어를 자연스럽게” 확장을 하면서도 표현 키워드 일치만으로 성급히
  규칙을 단정하지 않는다.
- 서로 다른 family가 동시에 언급될 때: 답을 지어내지 않고 “어느 규칙인지
  알려 달라”고 보류. 모르면 모른다 원칙의 자연어 판.
- 기존 느슨한 substring 규칙이 일반 문장에서 오탐하던 것을 줄임.

## 4. 한계

- `detect_rule_families`는 여전히 keyword 기반; 동의어·오타·비격식 표현은
  미지원 가능.
- 모호 prompt 안내는 candidate family 두 문구가 prompt에 들어있을 때만;
  예시 데이터만으로 family를 자동판별하지는 않는다.
- `clarify_rule_family` 후 사용자가 family를 명시하면 새 prompt로 다시 보내야
  함(clarification 대화 문맥은 아직 단순).
- 부정 대조8개는 손으로 만든 작은 컨트롤; 일반 자연어 밖 일반화 통계 아님.
- E72 400 roundtrip은 parse만; 대화 해결 정답은 family별 valid example5개씩.
- 전체152 tests.

## 5. 산출물

| 내용 | 경로 |
|---|---|
| family 감지 강화 | `src/hangul_core/seven_state_paraphrase.py` |
| clarification branch | `src/hangul_core/unified_dialogue.py` |
| E73 평가 | `src/hangul_core/e73_paraphrase_ambiguity_eval.py` |
| E73 결과 | `results/hangul_core/e73_paraphrase_ambiguity/summary.json` |
| 테스트 추가 | `tests/test_hangul_core_seven_state_paraphrase.py` (전체152 passed) |

