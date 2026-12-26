# HANGUL-CORE E52: 여러 도구와 상황별 도구 선택 정책

작성일: 2026-12-26 (KST), 새 목표 Round 50

## 0. 한 줄 결과

E50에는 `exact_task_solver` 도구 하나만 있었다. E52에서 ToolRegistry를
**4개 도구**로 확장하고, 불확실성 상황에 맞는 도구를 고르는
`ToolSelector`를 추가했다.

| 상황(kind) | 선택 도구 |
|---|---|
| main 대화 `verification_failed` | `exact_task_solver` |
| affine 부분증거 | `affine_candidate_search` |
| D7 부분증거 | `dihedral_candidate_search` |
| 부분 순열 증거 | `permutation_candidate_search` |

UnifiedDialogueManager의 E50 흐름도 이제 selector를 경유한다.

## 1. 도구들

`src/hangul_core/tools.py`:

- `exact_task_solver` — 기존. 지식 전이표로 다섯 과제 정확 계산.
- `affine_candidate_search(demo_before, demo_after, query)`:
  - affine 49후보 중 예시와 일치하는 함수 열거.
  - 반환 details: `status` (decided/ambiguous/inconsistent), `n_candidates`,
    `answer_candidates`, `probe_state`; output은 답 정수 또는
    `ambiguous:0,1`.
- `dihedral_candidate_search(...)`: D7 14함수 동일 형식.
- `permutation_candidate_search(n_states, demo_before, demo_after, query)`:
  - `permutation_evidence.analyze_partial_permutation` 결과를 ToolResult로 반환.

### ToolSelector

- `ToolSelector.select(kind, **arguments) -> ToolCall`.
- 알려진 kind·필수 argument를 검증.
- 현재는 **규칙 기반 고정 매핑**; 학습된 도구 선택 정책이 아니다.
- `UnifiedDialogueManager._tool_after_verification_failure`도 이제
  `ToolSelector.select("main_verification_failed", task, prompt)`를 사용.

## 2. E52 평가

`src/hangul_core/e52_tool_diversity_eval.py`
→ `results/hangul_core/e52_tool_diversity/summary.json`:

- 등록 도구 4개: exact_task_solver, affine_candidate_search,
  dihedral_candidate_search, permutation_candidate_search.
- selector 4상황 모두 올바른 도구 이름 확인.

| 도구 | 표본 | 초기 상태(ambiguous/decided) | probe 후 정답 |
|---|---:|---|---:|
| affine_candidate_search | 200 | 169 / 31 | **200/200** |
| dihedral_candidate_search | 200 | 169 / 31 | **200/200** |
| permutation_candidate_search (n5, n−2 예시) | 200 | 200 / 0 | **200/200** |

- 각각 1예시(affine/D7) 또는 n−2예시(permutation)에서 후보가 남았고,
  tool이 준 probe_state를 사용해 추가 관찰을 넣은 뒤 200/200 정답.
- E50 exact_task_solver의 기존 100/100·39 도구답변 검증은 유지(새 테스트 포함).

## 3. 해석

- “외부 도구를 모델이 불러올 수 있도록”을 **도구 하나**에서
  **도구 카탈로그 + 상황별 선택**으로 확장.
- 정확한 전이표 시뮬레이션, affine 후보열거, D7 후보열거, 부분 순열
  후보/probe를 모두 ToolCall/ToolResult 프로토콜로 노출.
- E47/E51 affine·D7 대화가 내부에서 하던 후보열거와 같은 계산이 이제
  외부 도구로도 호출 가능하지만, 이 대화들이 아직 registry를 경유하지는
  않는다(아래 한계).

## 4. 한계

- **도구 선택은 결정론적 hard-coded 매핑** — neural router/학습된 tool-use가 아님.
  현재 selector는 호출자가 알려 준 `kind`를 그대로 신뢰한다.
- E50 Unified의 자동 tool escalation은 여전히 main `verification_failed`만
  트리거; affine/D7 대화는 여전히 내부 후보열거를 사용하고 ToolRegistry를
  직접 호출하지 않는다(같은 기능의 코드가 이원화).
- 각 도구는 affine mod7·D7·순열 n5/6 등 알려진 함수족/공간 가정을 사용.
- ToolResult의 output과 details 형식이 도구마다 일부 다르다; 오류 코드/스키마
  정규화 미흡.
- 도구 호출 기록은 Unified.last_tool_call/result에만 있으며 CLI history나
  사용자 화면에 완전한 trace로 아직 표시하지 않는다.
- 전체 테스트 125 passed (tool selector/추가 도구 테스트1개 추가).

## 5. 다음 라운드

1. affine/D7 대화도 **registry 경유**로 통일해 중복 제거.
2. 도구 선택 근거·cost/model confidence를 포함한 정책; context-based router.
3. Tool call history/CLI 표시.
4. 한국어 자유 표현 변형을 affine·D7로 확장.

## 6. 산출물

| 내용 | 경로 |
|---|---|
| 다중 도구·selector | `src/hangul_core/tools.py` |
| Unified selector 경유 | `src/hangul_core/unified_dialogue.py` |
| E52 평가 | `src/hangul_core/e52_tool_diversity_eval.py` |
| E52 결과 | `results/hangul_core/e52_tool_diversity/summary.json` |
| 테스트 | `tests/test_hangul_core_tool_protocol.py` (전체125 passed) |

