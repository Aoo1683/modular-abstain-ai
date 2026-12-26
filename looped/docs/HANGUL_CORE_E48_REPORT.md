# HANGUL-CORE E48: D₇ wide seed 합의 게이트를 한국어 대화 runtime으로

작성일: 2026-12-26 (KST), 새 목표 Round 46

## 0. 한 줄 결과

E37/E39/E41/E42의 seed 합의 게이트를 실제 **한국어 D₇ 대화 관리자**에 넣었다.

- 상태 이름: `해·달·별·구름·비·눈·바람`
- prompt: “이동·반사 규칙을 예시로 알려줄게.” + `상태 수: 7`
- E42 wide D₇ 3 seeds (269,191 params)의 예측을 모아 합의 게이트
- **threshold 2 (2개 이상 동의)** 또는 **threshold 3 (3개 모두 동의)**

### E27 held-out test 1,176예시에서 실제 대화 경로

| threshold | 답변(coverage) | 답한 경우 정확도 | 보류(answer=None) | 틀린 답변 수 |
|---:|---:|---:|---:|---:|
| **2 (2/3 동의)** | **1,028 / 1,176 = 87.41%** | **83.66%** | 148 (12.59%) | 168 |
| **3 (3/3 동의)** | **504 / 1,176 = 42.86%** | **97.02%** | 672 (57.14%) | 15 |

- threshold2에서는 2/3 동의만 받아들이며, `ok=True`는 3/3 만장일치일 때만.
- threshold3는 보수적: 42.9%만 답하지만 97.0% 정확.
- 예시가 1개뿐이면 `d7_insufficient`, answer=None으로 “모르겠습니다” 보류.
- “왜?”, “답만”, “도와줘”, “초기화”도 제공.

## 1. 구현 — `dihedral_dialogue.py`

- `D7_NAMES = (해, 달, 별, 구름, 비, 눈, 바람)`
- `make_d7_prompt`, `parse_d7_prompt`, `looks_like_d7_prompt`.
- `DihedralConsensusDialogue(models, threshold=2)`:
  - `from_wide_d7_checkpoints()`가 E42 wide seed0–2 로드.
  - prompt → 역할토큰 `[x1, 7+y1, x2, 7+y2, 14+q]`.
  - 3개 모델 argmax 예측 수집 → 최대 동의 수.
  - threshold 이상 동의하면 `d7_consensus_solved`, answer 상태 이름.
  - threshold 미만이면 `d7_abstain`, answer=None, “예측이 일치하지 않습니다… 지금은 모르겠습니다.”
  - 3/3이면 `ok=True`; 2/3 accepted는 `ok=False`로 불확실성 표시.
  - thought: “wide seed 3개의 예측 … 중 N개가 …에 동의했습니다.”
  - 예시 1개: `d7_insufficient`, answer=None.
- 합의 게이트 helper(E37)를 대화 runtime에 실제 연결한 첫 사례.

## 2. 결과 상세

E48 `results/hangul_core/e48_d7_consensus_dialogue/summary.json`:

- threshold2 solved=1,028, abstained=148, wrong_answer=168.
  - coverage .8741496598639455, accuracy_on_solved .8365758754863813.
- threshold3 solved=504, abstained=672, wrong_answer=15.
  - coverage .42857142857142855, accuracy_on_solved .9702380952380952.
- 샘플:
  - prompt “예시: 해→달, 달→별 / 질문: 해 다음은?”
  - reply `<생각>wide seed 3개의 예측 1 / 1 / 1 중 3개가 달에 동의했습니다.</생각><답>달</답>`
- 1예시 prompt → `d7_insufficient`, answer=None.
- E48 `threshold2` 수치는 E42 wide gate와 일치(코드 재현 일관).

## 3. 해석

- 이제 “seed 합의가 다를 때 답하지 않는다”는 정책이 대화 응답에 실제로
  적용된다. threshold2는 12.6%를 보류하며, 답한 경우의 정확도는 개별 seed
  평균63.1%보다 높은83.7%.
- threshold3는 57.1%를 보류하고 답한 42.9%의 정확도가97.0%로 더 보수적.
- 단, threshold2 accepted 1,028개 중168개(16.3%)는 여전히 틀린다.
  합의는 “모를 때 답하지 않는” 보조 신호이지만 오류 없는 보장은 아니다.
- 새 objective의 “모를 때 모른다고 확실히 말하기”에 대한 구현: 1예시 부족은
  d7_insufficient, 불일치는 d7_abstain, 둘 다 answer=None.

## 4. 한계

- D₇ 완전증거(서로 다른 입력 2개)만. 1예시는 답하지 않음(active probe로 더
  좁히지 않음).
- E42 wide 3 seeds는 D₇ split20261226에서 학습된 그룹 하나뿐. 다른 split/
  seed 그룹으로 runtime gate를 검증하지 않았다.
- threshold2/3은 E37·E41 분석을 바탕으로 한 사후선택이며, 이 대화 runtime에서
  validation tuning하지 않았다.
- 통합 `UnifiedDialogueManager`·CLI에는 아직 라우팅을 연결하지 않았다.
  `DihedralConsensusDialogue`는 별도 manager.
- 합의 게이트는 3개 모델 inference 비용. 3/3 만장일치도97.0%로 3% 오류.
- 상태 이름 해·달·…은 임의이고 E38식 자유 표현 변형·affine 상태 이름과의
  parser 통합은 없다.
- 테스트2개 추가 → 전체 **120 passed**.

## 5. 다음 라운드

1. D7 대화를 Unified router/CLI에 연결.
2. D7 1예시 partial evidence → 후보(이동/반사) + active probe.
3. **uncertainty policy layer**: verification_failed·seed disagree·confidence low
   모두 “모르겠습니다”로 통일.
4. neural+affine 후보열거 hybrid, D7 gate의 validation tuning.

## 6. 산출물

| 내용 | 경로 |
|---|---|
| D7 합의 대화 | `src/hangul_core/dihedral_dialogue.py` |
| E48 평가 | `src/hangul_core/e48_d7_consensus_dialogue_eval.py` |
| E48 결과 | `results/hangul_core/e48_d7_consensus_dialogue/summary.json` |
| 테스트 | `tests/test_hangul_core_dihedral_dialogue.py` (전체120 passed) |

