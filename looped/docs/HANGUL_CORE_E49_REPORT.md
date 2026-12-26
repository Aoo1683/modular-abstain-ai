# HANGUL-CORE E49: D₇ 합의 게이트 → 후보열거 검증 단계로 확장 + 통합 라우터

작성일: 2026-12-26 (KST), 새 목표 Round 47

## 0. 한 줄 결과

E48의 D₇ seed 합의 대화는 threshold2에서 1,028개 답했지만 168개가 틀렸다.
새 objective(“필요하면 추론단계를 늘려 정답에 창발적으로 접근”, “헛소리 금지”)에
맞춰 **2단계 추론**으로 확장했다.

1. wide seed 3개의 합의 확인.
2. 합의가 약하거나 틀리면 **D₇ 후보열거(이동·반사 14함수)** 로 검증·교정.

### 결과 — E27 held-out test 1,176예시

| 항목 | 수치 |
|---|---:|
| 답변 coverage | **1,176/1,176 = 100%** |
| 답변 정답률 | **100%** |
| `d7_consensus_solved` (2/3+ 합의 & 후보열거 일치) | 860 |
| `d7_verified_solved` (합의 약함/불일치→후보열거 확정) | 316 |

- E48 threshold2 gate alone: 1,028 답변, 그 중168 오답, 148 보류.
- E49는 그 **168 오답과 148 보류를 모두 후보열거로 해결**.
- 합의가 threshold 이상이고 majority가 후보열거 정답과 같으면
  `d7_consensus_solved`(ok=True는3/3 만장일치일 때만).
- 그렇지 않으면 `d7_verified_solved`(후보열거로 확정, ok=True).

## 1. 구현 변경

### `dihedral_dialogue.py` — 2단계 fallback

- `DihedralConsensusDialogue(models, threshold=2, fallback=False)`에 `fallback` 인자.
- `from_wide_d7_checkpoints(threshold=2, fallback=False)`.
- `fallback=True`일 때:
  - 예시 두 쌍과 일치하는 D₇ 14함수 후보를 열거.
  - 후보가 유일하면 그 답을 정답으로 사용.
  - neural 합의가 충분하고 후보열거와 일치하면 `d7_consensus_solved`.
  - 합의가 약하거나 불일치면 `d7_verified_solved`(후보열거로 교정).
  - 후보가 없으면 `d7_inconsistent`, answer=None.
  - 후보가 다수면 `d7_ambiguous`, answer=None.
- 기존 `fallback=False` 기본 동작은 E48 재현용으로 보존.

### 통합 라우터·CLI

- `UnifiedDialogueManager`에 `d7=DihedralConsensusDialogue.from_wide_d7_checkpoints(
  threshold=2, fallback=True)` 추가.
- “이동·반사 규칙” prompt를 `d7`으로 라우팅; active d7에서 “왜?” 후속 유지.
- 통합 “도와줘”에 D7 형식 추가; “초기화”는 D7 문맥까지 삭제.
- E35의 기존 main·korean·affine 라우팅은 유지(테스트).
- `python -m hangul_core.chat_cli`도 통합 매니저를 쓰므로 D7 prompt를 자동 지원.

## 2. 검증

`src/hangul_core/e49_d7_verified_dialogue_eval.py`
→ `results/hangul_core/e49_d7_verified_dialogue/summary.json`:

- E27 D7 held-out 1,176예시: intent counts
  - `d7_consensus_solved`: 860
  - `d7_verified_solved`: 316
  - answer coverage1.0, answer correct1.0.
- 통합 라우터: sample prompt → d7_consensus_solved, active d7, answer 달.
- “왜?” 후속 → d7 task 유지.
- 통합 도움말에 D7 항목 포함, 초기화 후 d7.last_answer None·active None.
- 단위 테스트2개 추가(틀린 neural 합의를 fallback이 교정 / 통합 D7 라우팅) →
  전체 **120+2 = 122 passed**.

## 3. 해석

- 이제 D₇ 대화는 **합의가 불확실해도 더 세는 추론(후보열거 검증)** 으로
  100% 정답에 도달한다. E48에서 “모를 때 보류”했지만, **보류 전에 해볼 수 있는
  더 결정적인 방법이 있다는 걸 알고 쓴 것**.
- “과추론 주의”의 “추론을 무조건 금지하지 말 것”에 맞는 단계적 늘리기.
- 단, 이 100%는 **D₇ 함수족(14개)을 아는 후보열거**에 의존한다. 학습된 신경
  코어가 일반 추론을 100%로 해결한 것이 아니다. 신경 합의는 1차 빠른 경로·
  신뢰도 신호로 남고, 최종 정답 보장은 기호적 검증에서 나온다.
- 이 결과는 E45 affine 대화(후보열거+probe)와 같은 “방법 은행” 철학의 연장.

## 4. 한계

- D7 함수족 가정(이동·반사 14개)이 있어야 후보열거 가능. 일반 함수귀납 아님.
- 1예시만 있으면 여전히 `d7_insufficient`(능동 probe 없음).
- 후보열거 답은 E27 test 기준100%지만, 예시 노이즈·일관된 거짓 전제를
  탐지하지 못하는 E32 한계는 남음.
- E42 wide 3 seeds는 D₇ split20261226 그룹만 사용.
- 통합 매니저가 이제 D7용 wide 모델3개를 추가 로드해 초기화가 무거워짐.
- D7 후보열거가 항상 정답을 보장하는 것은 함수족 가정·예시 일관성에 한정된
  조건부 보장.
- 전체 122 passed.

## 5. 다음 라운드

1. **uncertainty policy layer**로 verification_failed·seed 불일치·후보 다수·
   confidence 부족을 공통 응답으로 처리.
2. D7 1예시 partial evidence → 이동/반사 후보 나열 + probe.
3. neural+후보열거 affine 하이브리드.
4. 자유 한국어 표현 변형을 affine·D7로.

## 6. 산출물

| 내용 | 경로 |
|---|---|
| D7 2단계 대화 | `src/hangul_core/dihedral_dialogue.py` (`fallback`) |
| 통합 라우터·CLI 갱신 | `src/hangul_core/unified_dialogue.py`, `chat_cli.py` |
| E49 평가 | `src/hangul_core/e49_d7_verified_dialogue_eval.py` |
| E49 결과 | `results/hangul_core/e49_d7_verified_dialogue/summary.json` |
| 테스트 추가 | `tests/test_hangul_core_dihedral_dialogue.py`, `test_hangul_core_unified_dialogue.py` (전체122 passed) |

