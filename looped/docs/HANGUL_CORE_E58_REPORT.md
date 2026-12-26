# HANGUL-CORE E58: 반증 우선 원자 프로그램 가설 생성·검증

작성일: 2026-12-26 (KST), 새 목표 Round 56

## 0. 한 줄 결과

미리 정의된 affine/D7/순열 후보군 밖으로 나가는 첫 단계로,
**원자 연산의 짧은 합성 프로그램**을 가설로 생성·실행 검증하는
`AtomicProgramInducer`를 구현했다. 통과 가설이 여럿이면 질문 상태가 아닌
미관찰 상태 중 **출력을 가르는 질문**을 선택해 반증한다.

### 가설 공간

- 상태 공간 Z₇, unary atom 21개:
  - `add0..6`, `mul0..6`(중복 제외), `sq`, `if_eq_add1_0..6`
    (x==c이면 x+1, 아니면 x)
- **깊이≤3 합성**: 서로 다른 함수 **1,900개**.
  affine 49개 포함, 비-affine 1,851개.
- 실행 검증: 프로그램 tuple을 왼쪽부터 적용해 모든 표본과 일치 여부 판정.

### E58 실험 (700개 비-affine 타깃)

초기 관찰 2개(무작위 결정론 seed), 질문 상태는 관찰에서 제외.
"성공"은 생존 가설 모두 질문 답에 동의할 때만.

| 정책 | budget1 | budget2 | budget3 | budget4 |
|---|---:|---:|---:|---:|
| passive(관찰0) | **0/700** | — | — | — |
| fixed-order | 27 | 234 | 397 | 513 |
| random | 33 | 257 | 409 | 513 |
| **active**(기대잔존충돌 최소화) | **20** | **290** | **424** | **513** |

- **active는 budget1에서 더 나빴고**, budget2/3에서만 이겼다.
- budget4에서 세 정책 모두 **513/700=73.29%**로 포화.
  active의 평균 질문은 2.951 vs random3.001 vs fixed3.060으로 소폭 적음.
- 남은 **187/700(26.7%)은 정직한 보류**. 예: identity를 질문상태2로 두고
  비질문 상태를 모두 관찰하면 질문 상태에서만 다른 가설 7개가 남아
  가능한 답 7개 → `success=False`.
- 성공한 경우 모두 생존 가설이 한 답에 동의하므로 `wrong_answers=0`.

### 미리 정의된 affine 기준선의 위험

같은 700개 비-affine 타깃에 기존 수동 `affine_candidates`를 2예시에
적용하면:

- 성공242, **오답458**, 보류0.

2점은 유한체 affine 함수를 유일하게 결정하므로 affine 후보열거기는
비-affine 규칙에서 **확신 있게 틀렸다**. 새 objective의 “미리 정의된
후보군 바깥”이 필요한 이유를 수치로 확인.

## 1. 구현

`src/hangul_core/atomic_program_induction.py`:

- `atomic_operations(p=7)` — atom 이름→함수 tuple, 중복 제거.
- `build_program_hypotheses(max_depth=3)` — BFS 합성, 함수별 최단 프로그램.
- `ProgramHypothesis(values, program)`.
- `execute_program(program, x, atoms)`.
- `AtomicProgramInducer`:
  - `consistent(demo_before, demo_after)` — 반증 통과 가설.
  - `candidate_answers(candidates, query)`.
  - `choose_query(..., strategy="active"|"random"|"fixed")`:
    active는 관찰 후 기대쌍충돌 `sum(count^2)/n` 최소화.
  - `run(target_values, ..., max_queries, strategy)` — 시뮬레이션 루프.
    unobserved·non-query 상태가 없거나 차이가 없으면 더 묻지 않고 보류.

## 2. 검증

`src/hangul_core/e58_atomic_program_induction_eval.py`
→ `results/hangul_core/e58_atomic_program_induction/summary.json`.

- 새 테스트3개:
  - atom21·가설1900·affine49 포함·execute 일치.
  - active 질문이 실제 구분력 있는지·예산 준수.
  - 질문 상태에서만 다른 가설7개 → success False·answers7 (정직 보류).
- 전체 **134 passed**.

## 3. 해석 — 조건부 채택, 전면 채택 아님

- 반증 우선 루프는 **생존 가설 전체가 질문 답에 동의할 때만** 답한다.
  불일치/불확실은 보류.
- active 질문은 중간 예산에서 같은 예산 대비 범위를 넓혔지만
  **모든 예산에서 이기지 않았고**, budget4 포화 후에는 성공률 이득이 없다.
  따라서 "active가 always 우월"이라는 주장은 **기각**.
  조건: budget2–3 범위에서만 질문 효율 이득, 예산 충분하면 단순 random/fixed와
  같은 정보 한계에 도달.
- 병목: 질문 상태를 제외하면 남은 관찰이 가설을 유일화하지 못하는
  **식별 불가** 사례 26.7%. 이는 질문 선택 정책이 아니라 가설 공간·허용
  질문집합의 한계.
- 가설공간은 여전히 1,900개를 **전수 열거**한다. “전수탐색 자체를
  대체”한 것이 아니라 그 위에 반증·능동질문 루프를 얹은 것.

## 4. 한계

- 아직 **Unified 대화·ToolRegistry·trace에 연결되지 않은 offline 모듈**.
  질문은 사용자에게 묻는 실제 dialogue turn이 아니라 시뮬레이션.
- **발명한 규칙의 임시 도구 승격·재사용(E59 목표) 미구현.**
- 도구 시퀀스 자율 조합 탐색(새 지침1)은 아직 별도 실험 필요.
- 프로그램 공간은 단일변수 Z₇, depth≤3, 제한된 조건분기(if_eq_add1)만.
  산술의 일반적 조합·2변수/다단계 분기·에러 복구 없음.
- 700표본 중 일부(187)는 질문 상태 자체를 관찰하지 않는 한 구분 불가.
  임의로 답하지 않고 abstain.
- active 정책은 budget1에서 random/fixed보다 나빴음. policy hyperparam은
  이 표본에 맞춰 선택한 사후 결과이며 보편성 검증 없음.
- 전체 134 tests.

## 5. 다음 라운드

1. **프로그램 가설 → 임시 ToolRegistry 도구 승격**과 후속 턴 재사용 검증.
2. 반증 루프를 실제 대화(`pending` + 질문 문장)로 연결.
3. 도구 시퀀스 자율 조합·검증기 루프(새 지침1)의 최소 구현·비용 비교.
4. 식별 불가 사례를 피하기 위한 가설공간 축소·질문 허용 정책.

## 6. 산출물

| 내용 | 경로 |
|---|---|
| 원자 프로그램 가설 모듈 | `src/hangul_core/atomic_program_induction.py` |
| E58 평가 | `src/hangul_core/e58_atomic_program_induction_eval.py` |
| E58 결과 | `results/hangul_core/e58_atomic_program_induction/summary.json` |
| 테스트 | `tests/test_hangul_core_atomic_program_induction.py` (전체134 passed) |

