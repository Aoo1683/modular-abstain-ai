# HANGUL-CORE E61: 자율 도구 시퀀스 조합·검증 루프 최소 구현

작성일: 2026-12-26 (KST), 새 목표 Round 59

## 0. 한 줄 결과

5개 unary 도구를 ToolRegistry에 등록하고, 단일 도구로는 못 푸는
미학습 조합 타깃 74개를 **도구 시퀀스 길이1→3 탐색 + 예시 검증 루프**로
풀었다.

### E61 결과 (74개 합성 타깃, 3예시 + 질문)

| 방식 | 성공 | 오답 | 보류 | 평균 도구호출 | 총 호출 |
|---|---:|---:|---:|---:|---:|
| 단일 도구(depth1) | **0** | 0 | 74 | 15.0 | 1,110 |
| naive 완전열거(depth3) | **62** | 0 | 12 | **1,295.93** | 95,899 |
| prefix 캐시(depth3) | 62 | 0 | 12 | 545.32 | 40,354 |
| **memo 캐시(depth3)** | **62** | 0 | 12 | **105.58** | 7,813 |

- 성공률 62/74 = **83.78%**; 오답0 (모든 생존 시퀀스가 질문 답에 동의할 때만 답).
- 완전열거 대비 **성공률 이득은 0**(동일). 대신 memo 캐시로 평균 도구 호출
  1,295.93→105.58 (**12.3× 감소**), prefix 캐시도 545.32 (2.38× 감소).
- naive/prefix/memo의 답·후보 집합 일치는 30표본 audit에서 **30/30**.
- 남은 12개는 생존 시퀀스들이 질문 답에서 갈려 answer=None으로 보류.

## 1. 구현 — `tool_sequence_composer.py`

- `build_unary_tool_registry()`:
  - `seq_add1`, `seq_mul2`, `seq_sq`, `seq_mul6`(neg), `seq_add4`
  - 각각 `ToolCall(..., {"x":0..6})` → ToolResult output 정수.
- `ToolSequenceComposer(registry, tool_names, max_depth=3)`:
  - 계획 = 도구 이름 tuple; 길이1..max_depth의 모든 시퀀스.
  - `solve(demo_before, demo_after, query, mode="naive"|"prefix"|"memo")`:
    - 모든 데모 입력에 시퀀스를 실행해 출력 일치 여부로 후보를 반증.
    - 생존 시퀀스의 질문 출력 집합이 하나면 답, 여럿이면 None.
    - `mode="naive"`: 시퀀스마다 매번 처음부터 모든 tool call 재실행.
    - `mode="prefix"`: prefix별로 데모 출력 tuple 캐시.
    - `mode="memo"`: `(tool,x)` 호출 결과 cache까지 공유.
  - `ComposerResult(answer, answer_candidates, consistent_plans, calls)`.

## 2. 평가

`src/hangul_core/e61_tool_sequence_composition_eval.py`
→ `results/hangul_core/e61_tool_sequence_composition/summary.json`:

- 타깃: 길이2·3 합성에서 단일 도구 함수가 아닌 **서로 다른 함수 74개**.
- 각 타깃에 3예시(seed61) + 미관찰 질문1개.
- `single_tool_depth1`: 0/74. 단일 도구 호출만으로는 전혀 해결 못함.
- depth3 완전탐색으로 62/74. 생존 계획이 모두 같은 질문 답을 내는 경우만
  answer; 12 abstain, wrong0.
- 모든 모드가 같은 62/74를 냈고, caching이 호출 횟수만 줄임.

## 3. 기각·채택 판정

- **“자율 도구 조합이 전수 탐색보다 더 많은 문제를 푼다”는 주장은 기각.**
  성공률은 naive·prefix·memo 모두 동일. 탐색은 여전히 전체 시퀀스 공간의
  완전 열거에 가깝고, 똑똑한 pruning/학습은 없다.
- 유일한 이득은 **호출 비용**: 동일한 `(tool,x)`를 반복 호출하지 않는 memo
  캐시로 평균 1,295.93→105.58. 이는 pure unary 도구 가정에서만 정당하며,
  부작용·확률적 도구에는 일반화되지 않는다.
- 12개 보류 원인은 다중 일관 시퀀스가 질문 답에서 갈리는 것. “답을 억지로
  만들지 않는” 규칙 유지.
- 도구 카탈로그 5개·깊이3의 작은 공간이라 완전 열거가 이미 가능했고,
  “조합 탐색 최소 구현”의 범위를 넘지 않는다.

## 4. 한계

- 오프라인 실험; Unified 대화·tool_events trace에 아직 연결되지 않음.
  ToolRegistry에 unary tools는 있지만 자동 시퀀스 조합을 대화에서 호출하지 않음.
- 시퀀스 공간은 고정 5도구, 길이≤3, 단일변수 Z7만.
- 3예시로 정해지지 않는 12건은 보류; active distinguishing 질문은 이번에 없음.
- naive 대량 호출은 합성용 도구 호출 카운트이며 실제 비용/시간은 별도 측정 안 함.
- memo 캐시는 순수 함수 가정. 부작용·상태변경·비결정적 도구에 부적합.
- “미학습 조합”은 별도 학습을 하지 않았음을 뜻함(훈련되지 않은 조합).
- 테스트2개 추가 → 전체 **142 passed**.

## 5. 다음 라운드

1. 시퀀스 합성을 Unified 대화/`tool_events`에 연결하고 도구 호출 trace.
2. Active distinguishing 질문·검증 실패 시 후속 시퀀스 탐색.
3. 시퀀스 검색 pruning(증거 기반)과 eager/lazy 비용 비교.
4. E60 발명 도구 catalog와 결합한 자율 조합.

## 6. 산출물

| 내용 | 경로 |
|---|---|
| 도구 시퀀스 조합기 | `src/hangul_core/tool_sequence_composer.py` |
| E61 평가 | `src/hangul_core/e61_tool_sequence_composition_eval.py` |
| E61 결과 | `results/hangul_core/e61_tool_sequence_composition/summary.json` |
| 테스트 | `tests/test_hangul_core_tool_sequence_composer.py` (전체142 passed) |

