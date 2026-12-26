# HANGUL-CORE E51: D₇ 1예시 부분증거 — 후보 답과 능동 probe

작성일: 2026-12-26 (KST), 새 목표 Round 49

## 0. 한 줄 결과

E48·E49 D₇ 대화는 예시가 1개면 `d7_insufficient`로 끝났다. E51에서는
1예시 증거를 실제로 활용한다:

- 하나의 상태→상태 예시로는 **이동(shift)과 반사(reflection) 두 후보**가 남는다.
- 질문이 이미 예시 입력이면 그 출력 하나로 답이 확정된다.
- 질문이 미관찰이면 가능한 답 후보 2개를 보여주고, **질문 아닌 미관찰 상태를
  probe로 질문**한다.
- 관찰 응답 1회 후 후보가 하나로 좁아져 정답.
- 잘못된 후속 예시는 거부·pending 유지.

### E27 held-out 전체 1,176예시 (1예시 prompt)

| 구분 | 수 | 정답 |
|---|---:|---:|
| 질문이 그 예시 입력에 있음 → 즉시 확정 | 168 | **168/168** |
| 질문 미관찰 → ambiguous (후보 답 2개) | 1,008 | — |
| probe 관찰 1회 후 확정 | 1,008 | **1,008/1,008** |

- 전체 즉시 또는 비로 해결 1,176/1,176.
- 통합 라우터에서도 ambiguous 때 `active=d7`/pending 유지 →
  후속 `상태→상태` 관찰이 D7로 유지되어 정답.

## 1. 구현 — `dihedral_dialogue.py`

- `PendingDihedralEvidence(demo_before, demo_after, query_state)`.
- `DihedralConsensusDialogue.pending`.
- `_candidates(before, after)` → D7 14함수 중 예시와 모두 일치하는 후보.
- `_partial_turn(before, after, query)`:
  - 후보 없음 → `d7_inconsistent`, answer=None.
  - 후보 답 하나 → `d7_verified_solved` (예: 질문이 관찰됨).
  - 후보 답 여럿 → `d7_ambiguous`, `pending_partial=True`, 후보 답 나열,
    질문 아닌 미관찰 상태로 probe 질문.
  - probe 후보가 없으면 `d7_insufficient` answer=None.
- `_solve`가 예시 1개일 때 `d7_insufficient` 대신 `_partial_turn` 호출.
- `_parse_followup`: `상태→상태` 후속 관찰 파싱.
- 대화 `handle`에서 pending 중 관찰이 오면 후보 재계산; 후보가 없으면
  `d7_inconsistent` 반환하면서 기존 pending 유지; 결정되면 answer.
- 통합 `UnifiedDialogueManager._route`: D7 pending 중 arrow/followup을 d7로
  라우팅하도록 추가.

## 2. 결과

`src/hangul_core/e51_d7_partial_evidence_eval.py`
→ `results/hangul_core/e51_d7_partial_evidence/summary.json`:

- n=1,176; immediate solved=168, immediate correct=168.
- ambiguous=1,008, probe resolved=1,008, probe correct=1,008.
- unified: `d7_ambiguous` active d7 pending → second `d7_verified_solved`
  active d7 answer=별 expected=별.

## 3. 해석

- E48·E49에서 “1예시면 보류”였던 한계를, **후보 답 제시 + 추가 관찰 요청**
  으로 해결. “모를 때 모른다”를 넘어 **어떤 정보가 부족한지 후보와 질문으로
  드러내고, 정말 유일해질 때만 답한다.**
- affine E47의 1예시→probe 흐름을 D₇에도 적용한 셈.
- E49 2예시 fallback(후보열거)와 함께 D₇는 1예시·2예시 모두 처리.
- “추론 방법의 다양성”: seed 합의, 후보열거, probe; D₇ 대화에 세 방식이 공존.
- 여전히 D₇ 함수족(이동·반사) 가정의 기호적 후보열거이며 neural 추론개선은 아님.

## 4. 한계

- 1예시만 지원; 0예시·중복/불완전 예시 등은 다루지 않음.
- 후보열거는 D₇ 14함수 가정을 알 때만 성립. 일반 함수귀납 아님.
- probe 선택은 “질문 아니고 관찰되지 않은 가장 작은 상태”라는 단순 규칙.
- 일관된 거짓 전제·노이즈 탐지는 E32 한계 그대로.
- 통합/CLI에서 D7 wide 모델3개 로드 비용.
- 전체 테스트 124 passed (기존 D7 부분증거 테스트를 새 동작에 맞게 갱신).

## 5. 다음 라운드

1. 다른 도구/도구 선택 정책(ToolRegistry에 후보열거·probe 추가).
2. D7 0예시·다중 후보의 일반 probe 정책.
3. 한국어 자유 표현 확장(affine·D7).
4. Tool call history/CLI 표시.

## 6. 산출물

| 내용 | 경로 |
|---|---|
| D7 부분증거·probe 대화 | `src/hangul_core/dihedral_dialogue.py` (`PendingDihedralEvidence`, `_partial_turn`) |
| 통합 pending 라우팅 | `src/hangul_core/unified_dialogue.py` |
| E51 평가 | `src/hangul_core/e51_d7_partial_evidence_eval.py` |
| E51 결과 | `results/hangul_core/e51_d7_partial_evidence/summary.json` |
| 테스트 | `tests/test_hangul_core_dihedral_dialogue.py` (전체124 passed) |

