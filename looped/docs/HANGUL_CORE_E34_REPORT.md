# HANGUL-CORE E34: 부분 순열 증거를 한국어 대화로 — 반복 probe와 복구

작성일: 2026-12-26 (KST), 새 목표 Round 32

## 0. 한 줄 결과

E33의 부분 증거 분석을 E31 `KoreanInductionDialogue`에 연결했다. 이제
한국어 대화에서 예시가 부족한 순열 질문을 받으면:

1. 가능한 답 후보를 나열하고
2. 질문이 아닌 미관찰 상태를 추가 예시로 질문하고
3. 사용자가 `초록→보라` 같은 관찰을 주면 문맥에 추가해 다시 계산한다.
4. 부족하면 **다시 probe 질문**, 유일해지면 `<생각>/<답>`으로 답한다.
5. 잘못된 후속 예시는 거부하고 이전 pending 증거를 유지한다.

### 결과 (n=5·n=6, 각 300 held-out 표본)

| 시나리오 | 결과 |
|---|---:|
| n−2 예시 → ambiguous | 100% |
| probe 1회 후 resolved·정답 | **100%**, 평균 probe 1.0회 |
| n−3 예시 → probe 반복 | 100% ambiguous, **평균 2.0회·최대 2회**, resolved·정답 **100%** |
| 질문이 이미 예시에 있는 부분증거 → 즉시 확정·정답 | **100%** |
| 잘못된 후속 예시(50표본) → pending 유지 | **100%** |
| 거부 후 올바른 예시로 회복·정답 | **100%** |

기존 E31의 완전증거 한국어 대화 10/10 검사도 유지됐다.

## 1. 구현

### `KoreanInductionDialogue`

- `pending_partial: PartialInductionContext(n, demo_before, demo_after, query_state)`
- 부분증거 프롬프트는 첫 줄에 **`상태 수: 5` 또는 `상태 수: 6`** 을 적는다.
  예시가 적은 n=6 프롬프트는 예시 개수만으로 n=5 완전증거와 구별할 수 없기
  때문이다. 도움말에도 안내.
- `_answer_prompt`:
  - 명시된 n 또는 예시 개수(n=5:4쌍, n=6:5쌍)로 n을 정한다.
  - 예시 쌍 `k < n−1`이면 `analyze_partial_permutation`으로 후보 분석.
  - `k == n−1`이면 기존 Transformer `KoreanPermutationInductionSystem` 호출.
- 부분증거:
  - `ambiguous` → `permutation_ambiguous` 응답, `pending_partial` 저장.
  - `decided` → 심볼릭 답을 `<생각>…</생각><답>…</답>`으로 실현. (confidence
    필드는 1.0이지만 “주어진 전제에서 구조적으로 확정”이라는 뜻이지, 확률
    보정된 확신도는 아니다.)
  - `inconsistent` → 답 없이 `permutation_inconsistent`.
- 후속 관찰:
  - `_parse_followup_demo`: `예시2: 초록→보라` 또는 `초록→보라`를 파싱.
  - `add_demo` 후 재분석. 계속 ambiguous면 pending 갱신 + 다음 probe 안내.
  - 새 관찰이 현재 pending과 모순이면 `permutation_inconsistent` 반환;
    **pending은 지우지 않는다.**
  - `초기화`는 pending까지 삭제.
  - pending 중 “왜?”는 아직 확정하지 않은 후보 상태를 설명.
- `DialogueTurn.pending_partial` 필드 추가.

## 2. 대화 예시

```text
상태 수: 5
규칙을 예시로 알려줄게.
예시: 빨강→노랑, 파랑→보라, 노랑→빨강
질문: 보라 다음은?

도우미: 예시만으로는 질문의 답을 하나로 정할 수 없습니다.
        가능한 답은 파랑 / 초록입니다.
        예를 들어 '초록 다음에는 무엇이 되는지'를 알려주세요.

사용자: 초록→초록

도우미: <생각>주어진 예시와 순열 구조로 질문 상태 보라의 다음 상태는 파랑입니다.</생각><답>파랑</답>
```

## 3. E34 실험

`src/hangul_core/e34_partial_dialogue_eval.py`:

- n=5·n=6 held-out에서 각 무작위 300예시를 사용.
- 시나리오:
  1. 질문을 제외한 입력 n−2개를 예시로 주고 대화 → ambiguous 예상 → probe
     관찰을 gold 순열에서 제공 → 답 확인
  2. 더 적은 입력 n−3개 → `pending_partial`이 사라질 때까지 반복 관찰 →
     probe 횟수·정답 확인
  3. 질문이 예시에 포함된 부분증거 → 바로 `permutation_solved`인지 확인
  4. 앞 50표본에서 일부러 이미 쓰인 출력과 충돌하는 후속 예시를 보냄 →
     `permutation_inconsistent` + pending 유지 → 올바른 예시로 회복.
- 각 시나리오 앞에는 `초기화`로 대화 상태를 리셋했다(모델 재로드 없이).

## 4. 해석 — 지침과의 연결

- “과추론 주의”를 지키면서 “필요하면 추론을 계속”:
  증거가 부족하면 답을 지어내지 않고, **후보 답을 투명하게** 보이고, 한 번의
  정보가 더 필요한지 계산해 질문한다.
- n−3 예시에서는 1회 probe 후에도 후보가 남아 **두 번** 질문했다. 즉 “한 번
  더 생각하기”가 아니라 **필요한 만큼 관찰을 이어 받아** 추론을 진행한다.
- 질문 상태가 이미 관측됐다면 전체 순열이 아직 미정이어도 답이 확정된다는
  점도 구현·검증됨.
- 핵심 증거 분석은 **기호적 순열 후보열거**이며 learned Transformer가 아니다.
  완전증거에서 한국어 해석을 담당하는 Transformer와 역할을 분리했다.

## 5. 한계

- 부분증거 프롬프트에는 명시적 **`상태 수: n` 줄이 필요**하다. 이 줄이 없는
  n=6 부분증거(예시 4쌍)는 n=5 완전증거로 오인될 수 있다(구조적으로 텍스트만
  으로 구별 불가). 도움말에 안내했지만 UX 약점.
- 부분증거 시나리오는 n−2·n−3 예시만. 더 적은 예시(0~1개), probe 3회 이상
  체계적 평가는 미시험.
- probe 선택은 “가장 작은 미관찰 상태”라는 단순 규칙. 비용·오류 가능성·
  질문 피로도를 고려하지 않는다.
- 후속 예시 파서는 `상태→상태` 형식만. 자유 문장은 파싱하지 못한다.
- E32에서 남은 “일관된 거짓 전제”는 여전히 탐지 불가. 부분증거는 “주어진
  전제가 참”이라는 가정 아래 일관성을 계산한다.
- sampled 임의 300표본, n=5·6 및 시드 고정. 적대적 분포·다른 state name
  set·n=4는 미지원.
- 전체 테스트 106 passed (부분증거 대화 테스트 2개 추가).

## 6. 다음 라운드

1. **통합 dialogue router:** E31 한국어 귀납 대화와 기존 `LimitedDialogueManager`
   (색·상자·수·괄호·퀴즈)를 하나의 발화 라우팅으로 연결.
2. 더 적은 예시의 다단계 probe 정책, probe 비용·질문 최소화.
3. confidence/다중 seed 앙상블·불일치 보류.
4. D₇·affine의 validation 기반 early stopping·안정성.
5. 자유 한국어 표현 변형.

## 7. 재현 명령

```powershell
cd C:\looped
.venv-rocm\Scripts\python.exe -m hangul_core.e34_partial_dialogue_eval
.venv-rocm\Scripts\python.exe -m hangul_core.e31_korean_induction_dialogue_eval
.venv-rocm\Scripts\python.exe -m pytest -q
```

## 8. 산출물

| 내용 | 경로 |
|---|---|
| 부분증거 대화 통합 | `src/hangul_core/korean_induction_dialogue.py` (`PartialInductionContext`, `pending_partial`) |
| E34 평가 | `src/hangul_core/e34_partial_dialogue_eval.py` |
| E34 결과 | `results/hangul_core/e34_partial_evidence_dialogue/summary.json` |
| E31 재검증(완전증거) | `results/hangul_core/e31_korean_induction_dialogue/summary.json` (10/10) |
| 테스트 | `tests/test_hangul_core_korean_induction_dialogue.py` (전체 106 passed) |

