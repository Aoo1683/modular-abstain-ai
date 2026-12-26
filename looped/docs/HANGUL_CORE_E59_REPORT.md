# HANGUL-CORE E59: 발명한 프로그램 가설의 임시 도구 승격·재사용

작성일: 2026-12-26 (KST), 새 목표 Round 57

## 0. 한 줄 결과

E58의 원자 프로그램 가설을 **임시 ToolRegistry 도구**로 승격하고,
후속 호출과 합성 탐색에서 재사용함을 검증했다.

### 결과

| 항목 | 수치 |
|---|---:|
| E58 budget4 성공 513 중 전체 함수까지 고유 확정 | **491** |
| 그중 임시 도구로 승격 | **491/491** |
| 승격 도구의 후속 입력 검증 호출 (7입력 ×491) | **3,437/3,437 정답** |
| 합성 hard 타깃 (`add3∘f`, 원래 깊이3 공간에 없음) | **248** |
| 승격 atom 넣은 깊이2 탐색으로 발견 | **248/248** |
| 발견된 프로그램이 승격 atom을 실제 사용 | **248/248** |
| 기존 깊이3 공간 | 1,900 함수 |
| 기존 깊이4 공간 (승격 없이 전수) | 13,927 함수 |
| 승격 atom 포함 탐색공간 평균 크기 | **258.30 함수** |
| demote 후 호출 | `demoted=True`, `call_after_ok=False` |

- E58 성공513 중 남은22개는 생존 가설 여럿이 질문 답 하나에만 동의한
  경우라 **승격 대상에서 제외**했다(새 질문에서 틀릴 수 있음).

## 1. 구현

### atomic_program_induction.py

- `build_program_hypotheses(max_depth, p, extra_atoms=None)`:
  승격된 규칙 함수를 추가 atom으로 넣어 합성 가설 공간을 다시 열거 가능.

### tools.py

- `ToolRegistry.unregister(name)` 추가(도구 데모션).

### program_tool_promotion.py — `ProgramToolPromoter`

- `promote(hypothesis)`:
  - 이름 `induced_rule_N`.
  - handler(arguments={"x": x}):
    - 저장된 program을 매 호출시 `execute_program`으로 재실행.
    - 검증 당시 values와 불일치하면 오류 ToolResult(답을 내지 않음).
    - 성공 시 output=상태 정수, details program/kind.
  - registry.register; promoted[name]=hypothesis.
- `demote(name)`: registry에서 제거하고 promoted에서 삭제.
- `call(name,x)`: ToolCall 생성/registry.call.

## 2. E59 검증

`src/hangul_core/e59_program_tool_promotion_eval.py`
→ `results/hangul_core/e59_program_tool_promotion/summary.json`:

1. E58과 같은 700 타깃으로 active budget4 실행 → unique491.
2. 491개 모두 승격. 각 도구를 x=0..6에 호출 → 3437/3437 정답.
3. 합성 타깃 `g(x)=(f(x)+3) mod7`. 원래 깊이3 공간에 있는 것은 제외 →
   hard248개.
   - 승격 도구를 registry 호출로 7입력 평가해 atom 값 얻음.
   - extra_atoms={name: values}로 깊이2 BFS → 248 모두 g 발견,
     모든 발견 프로그램이 name 포함.
   - 기존 깊이4 공간에도248 모두 포함(=승격 없는 baseline은 더 큰 공간).
   - 확장 깊이2 공간 평균 258.30함수 vs 원래 깊이4 13,927함수.
4. demotion 후 ToolCall 실패 확인.
5. 새 테스트2개 추가 → 전체 **136 passed**.

## 3. 해석

- “발명한 규칙 → 검증 → 임시 도구 등록 → 등록 도구로 후속 입력 바로 풀이”
  루프의 최소 구현.
- 승격 규칙을 새 atom으로 쓰면 원래 깊이4 전수 탐색이 필요했을 타깃을
  깊이2·평균258함수 공간에서 찾는다. **단순 전수공간 대비 탐색공간 ~54× 축소**
  (실측 시간이 아니라 이론 함수 수 비교).
- 승격 조건을 “질문 답 일치”가 아니라 “고유 함수 확정”으로 강제한 것이
  정직성 핵심. E58의 22개 query-only successes는 승격하지 않음.
- “도구가 발명됨” 단계로 나아갔으나, 지침4의 추적·대화·비용은 아래 한계.

## 4. 한계

- **UnifiedDialogueManager·CLI 대화 턴과 아직 연결되지 않음.** “후속 턴”은
  registry.call을 반복 호출한 오프라인 검증이며 사용자 한국어 질문에
  새로운 발명 규칙을 적용하는 대화 흐름은 다음 과제.
- **tool_events/last_tool_call 추적에 승격 도구 호출이 자동 기록되지 않음**
  (Unified.handle 밖의 registry.call이므로). 발명 tool trace는 아직 미연결.
- 합성 재사용 검증은 고정 `add3∘f` hard 타깃248개. 다른 조합·더 큰 깊이·
  일반화는 미검증.
- 491개를 전부 동시에 registry에 등록한 상태에서 평가; 실제 세션의 도구
  수 제한·만료·이름 충돌 정책 없음.
- demote는 명시 호출할 때만; 대화 초기화와 자동 연동 안 됨.
- 승격은 “unique function” 발견에 의존하므로 E58 실패187개·multi successes22는
  도구가 되지 못함.
- 248 hard 타깃은 `g not in original depth3` 필터; 대부분 원래 depth4
  공간에 있으므로 승격 없는 baseline도 깊이를 늘리면 풀 수 있음.
  “승격이 유일한 해법”은 아님.
- 전체 136 passed.

## 5. 다음 라운드

1. 승격 도구를 **Unified 대화 한국어 prompt + tool trace**에 연결.
2. 반증 대화(pending·판별 질문)–승격–후속 질문 실제 턴 검증.
3. autonomous tool sequence composition / 검증 루프(새 지침1).
4. 도구 수명·세션 초기화·후속 발명 규칙 조합의 비용 측정.

## 6. 산출물

| 내용 | 경로 |
|---|---|
| 임시 도구 승격 | `src/hangul_core/program_tool_promotion.py` |
| extra_atoms 합성 지원 | `src/hangul_core/atomic_program_induction.py` |
| registry unregister | `src/hangul_core/tools.py` |
| E59 평가 | `src/hangul_core/e59_program_tool_promotion_eval.py` |
| E59 결과 | `results/hangul_core/e59_program_tool_promotion/summary.json` |
| 테스트 | `tests/test_hangul_core_program_tool_promotion.py` (전체136 passed) |

