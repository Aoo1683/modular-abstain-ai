# HANGUL-CORE E47: affine 후보열거·능동 probe를 한국어 대화로

작성일: 2026-12-26 (KST), 새 목표 Round 45

## 0. 한 줄 결과

E45의 affine **방법 은행**(후보열거·검증·probe)을 한국어 대화에 연결했다.

- 상태 이름: `영·일·이·삼·사·오·육`
- 2예시 prompt → 유일한 affine 함수를 찾아 `<생각>/<답>` 응답
- 1예시 prompt → 질문이 이미 예시면 즉시 정답; 미관찰이면 **가능한 답 후보 + probe 질문**
- probe 관찰 1회 후 **유일해져 정답**
- 모순 예시는 `affine_inconsistent`, **answer=None**으로 답하지 않음
- 통합 라우터·도움말·초기화에 연결

### 결과 (E26 affine held-out, 7상태)

| 검사 | n | 결과 |
|---|---:|---:|
| 2예시 완전증거 → affine_solved·정답 | 3,528 (전체 held-out) | **100%** |
| 1예시, 질문이 이미 예시에 있음 → 즉시 확정 | 141 | **100%** |
| 1예시, 질문 미관찰 → ambiguous | 859 | 100% |
| 그 859개 probe 1회 응답 후 affine_solved·정답 | 859 | **100%** |
| 모순 예시 → affine_inconsistent, answer=None | — | 통과 |
| 통합 라우터가 “일차 규칙” prompt → affine 대화로 | — | 통과 |

## 1. 구현 — `affine_dialogue.py`

### 한국어 prompt

```text
일차 규칙을 예시로 알려줄게.
상태 수: 7
예시: 일→삼, 사→오
질문: 이 다음은?
```

- 상태 이름은 한국어 수사 7개 `AFFINE_NAMES`(0..6).
- `make_affine_prompt`, `parse_affine_prompt`, `looks_like_affine_prompt`.

### 대화 동작

- `affine_candidates`로 49개 affine 함수 후보를 예시와 대조.
- 질문 답 후보가 하나면 `affine_solved`; 후보가 여럿이면 `affine_ambiguous`,
  `PendingAffineEvidence` 저장, 가능한 답 나열·probe 질문.
- 질문이 이미 예시 입력이면 전체 함수가 미정이어도 그 답은 하나이므로 확정.
- probe 응답 `상태→상태`를 후속 파싱 → 후보 재계산 → 유일해지면 resolved.
- 후속 예시가 기존 후보와 모순이면 `affine_inconsistent` 반환, 이전 pending 유지.
- “왜?”, “답만”, “초기화”, “도와줘” 지원.
- 결과는 `<생각>…</생각><답>…</답>` 한국어 템플릿.

### 통합 라우터

- `UnifiedDialogueManager.affine` 추가.
- `looks_like_affine_prompt`(“일차 규칙” 포함)를 permutation보다 먼저 판별.
- pending/active 후속 질문은 affine 대화로 유지하며 “초기화”는 세 대화
  (main·korean·affine) 모두 초기화.
- 통합 도움말에 일차함수 규칙 귀납 형식 추가.

## 2. 해석

- E26/E44의 neural affine core는 ~28–31%에 머물렀다. 같은 affine 과제에서
  **후보열거·검증·능동 probe라는 기호적 방법 은행**은 E26 held-out 전체에서
  100%를 얻었다.
- “스케일 vs 방법”: affine에서는 스케일이 아니라 method bank가 결정적이었다.
- 새 objective의 “추론 방법의 다양성을 각양각색으로 추가”에 해당하는 한 갈래:
  후보 생성 → 예시 일관성 필터 → 질문이 미정이면 추가 관찰 요청 → 유일해질 때만
  확정 답. 불일치면 답하지 않는다.
- “모를 때 모른다”: 1예시로 질문 미관찰이면 답 후보를 나열하고 보류/질문;
  모순 예시면 answer=None.

## 3. 한계

- **신경망 affine 코어를 개선한 것이 아니다.** affine 함수족을 아는 사람의
  후보열거(기호적 계산)이며, 일반 함수귀납이나 고급 한국어 이해가 아니다.
- 7상태·affine mod7 가정. 다른 modulus·비가역 함수·다중 규칙·노이즈 확률모델 없음.
- prompt는 “일차 규칙을…” + `상태 수: 7` + 예시/질문 고정 템플릿만.
  E38식 자유 표현 변형은 affine에 적용하지 않았다.
- 1예시는 probe 1회로 충분(유한체 affine). 더 적은 예시/불완전한 응답의 다단계
  대화는 다루지 않았다.
- 1예시 평가는 1,000표본, 2예시는 전체3,528.
- 이 method bank를 neural E26/E44 예측과 결합하지 않았다(하이브리드 아님).
- D₇(이동·반사)은 이번 한국어 대화에 넣지 않았다(기존 E27/E42 wide 실험은
  추상 상태 id).
- 전체 테스트 118 passed (affine dialogue 테스트2개 추가).

## 4. 다음 라운드

1. **method router**: neural affine 약한 예측과 후보열거 결과를 결합해
   “neural 동의 시 신뢰/아니면 후보열거” 같은 hybrid.
2. uncertainty policy 통합: 검증 실패·confidence 부족·seed 불일치 모두
   “모르겠습니다”로 보류.
3. D₇도 한국어 대화·probe로.
4. affine prompt 자유 표현 변형·다중 modulus.

## 5. 산출물

| 내용 | 경로 |
|---|---|
| 한국어 affine 대화 | `src/hangul_core/affine_dialogue.py` |
| E47 평가 | `src/hangul_core/e47_affine_dialogue_eval.py` |
| E47 결과 | `results/hangul_core/e47_affine_dialogue/summary.json` |
| 통합 라우터 갱신 | `src/hangul_core/unified_dialogue.py` |
| 테스트 | `tests/test_hangul_core_affine_dialogue.py` (전체118 passed) |

