# HANGUL-CORE E65: 발명 도구 catalog + 능동 판별 질문

작성일: 2026-12-26 (KST), 새 목표 Round 62

## 0. 한 줄 결과

E64의 발명 도구 3개가 들어간 확장 catalog에 **active probe 대화**를 적용했다.
초기 21/35 → ambiguous 14개에 판별 질문 → **34/35 정답**, 1개만 보류.

### E65 결과 (E64와 같은 35개 합성 타깃, 확장 catalog depth2)

| 항목 | 결과 |
|---|---:|
| 초기 solved (probe 전) | 21 / 35 |
| 초기 ambiguous | 14 |
| active probe 후 추가 해결 | 13 |
| 후 final solved | **34 / 35** |
| final abstain | 1 |
| 총 probe | 25 (타깃당 최대 3) |
| 초기 ambiguous의 1회 질문 성공 | active **6** · fixed 5 · random(seed0) 3 |

- E64: 기본 도구 깊이3 11정답(3오답) vs 발명 포함 깊이2 21정답(오답0).
- E65는 21→34로 다시 +13 성공.

## 1. 구현·평가

### ToolSequenceDialogue 일반화

`src/hangul_core/tool_sequence_dialogue.py`:

```python
ToolSequenceDialogue(registry=None, tool_names=TOOL_NAMES, max_depth=3)
```

- 기본은 E62와 동일.
- 외부에서 발명 도구가 포함된 registry와 tool_names, max_depth=2를 주입 가능.

### E65 평가

`src/hangul_core/e65_induced_catalog_active_probe_eval.py`
→ `results/hangul_core/e65_induced_catalog_active_probe/summary.json`:

- E64와 같은 3개 induced rule을 `ProgramToolPromoter`로 base registry에 등록.
- 35개 타깃·같은 seed setup으로 ToolSequenceDialogue를 반복 실행.
- ambiguous 중 하나라도 있을 때 active probe로 진행; 예산6.
- 초기 ambiguous에 대한 fixed/random(seed0) 1회 질문 성공 수 비교.
- 1개는 예산6·질문총25 후에도 abstain.

## 2. 해석

- E64의 “발명 도구로 성공률↑”에 E62의 “능동 판별 질문”을 결합하면
  **34/35**까지 올라간다. 남은 1개는 정직 보류.
- 확장 catalog에서도 active가 1회 질문 예산에서 fixed/random보다 나았지만
  (6 vs5 vs3) 표본이14로 매우 작고 한 seed 비교이다.
- 여전히 핵심은 catalog 표현력·질문 관찰이며, 탐색 알고리즘이 완전열거보다
  더 똑똑해진 것은 아니다.

## 3. 한계

- E65는 `ToolSequenceDialogue`를 직접 확장 registry로 사용한 offline 대화
  실험이며, Unified 메인 `toolseq`/`tool_events`에 발명 도구 catalog가
  상시 연결된 것은 아니다.
- 발명 규칙은 `add1,mul2,if_eq_add1_0..2` 3개뿐.
- fixed/random 기준선은 1 seed, 14표본; E63처럼 100seed 반복은 하지 않았다.
- 1개 최종 보류는 “질문 예산6” 안에서 해결되지 않았다. 이는 정직 보류지만
  추가 질문/다른 질문정책으로 해결 가능성은 미검증.
- probe 25회는 실제 대화 호출 비용·시간이 아니라 질문 횟수만.
- E65 테스트는 탭 custom catalog 인자 검증 1개 추가 → 전체144 tests.

## 4. 산출물

| 내용 | 경로 |
|---|---|
| ToolSequenceDialogue 일반화 | `src/hangul_core/tool_sequence_dialogue.py` |
| E65 평가 | `src/hangul_core/e65_induced_catalog_active_probe_eval.py` |
| E65 결과 | `results/hangul_core/e65_induced_catalog_active_probe/summary.json` |
| 테스트 추가 | `tests/test_hangul_core_tool_sequence_dialogue.py` (전체144 passed) |

