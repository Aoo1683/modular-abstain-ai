# HANGUL-CORE E70: 다섯 과제 합성 검증실패에 대한 정보도구 자기문답 확장

작성일: 2026-12-26 (KST), 새 목표 Round 67

## 0. 한 줄 결과

E69까지 main 자연 검증실패 39건(bracket만)에서 확인한 자기문답 경로를
**다섯 과제 전체 OOD 2,176개**에 합성 주입해 시험했다.

### E70 결과 — 모든 OOD prompt를 verification_failed로 강제

| 항목 | 결과 |
|---|---:|
| 대상 | **2,176** (5과제 OOD 전체) |
| tool_answer | **2,176** |
| 정답 | **2,176 / 2,176** |
| loop_solved | **2,176** |
| one_step | 2,176 |
| exact_task_solver_method | 2,176 |
| median latency | 0.0191 ms |
| p95 latency | 0.0307 ms |
| max latency | 0.3384 ms |

- by-task 전체 성공: color192, box192, branch512, number640, bracket640.
- 사용자 질문은 전부0 — 정보 있는 내부 도구가 답을 제공.
- 단, 자연 발생 검증실패는 여전히 bracket_depth 39건뿐이며 나머지는
  **합성 주입**한 스트레스 시험이다.

## 1. 방법

`src/hangul_core/e70_self_questioning_cross_task_eval.py`:

- 각 과제 OOD prompt에 대해
  `DialogueTurn("verification_failed", task=task, answer=None, ok=False)`을 만들어
  `UnifiedDialogueManager._tool_after_verification_failure(prompt, fake)` 호출.
- 반환 intent가 tool_answer인지, answer==gold인지, `u.last_self_question`이
  solved·1step·exact_task_solver인지 확인.
- `perf_counter`로 loop path 호출 시간만 측정.
- summary JSON:
  `results/hangul_core/e70_self_questioning_cross_task/summary.json`.

## 2. 해석

- E69의 “정보도구 자기문답”이 bracket만의 특례가 아니라 **다섯 과제의
  지식팩 전이표 시뮬레이터(exact_task_solver) 전체**에 작동함을 확인.
- 2,176개 모두 1스텝의 내부 도구 호출로 정답; 사용자 질문 0.
- 지연은 매우 낮음(함수 호출 기준): median0.019ms, p95 0.031ms.
  단, 인위적 실패 주입에 대한 것입니다.

## 3. 한계

- **합성 검증실패**이므로 natural error distribution이 아님.
- exact_task_solver는 지식팩 전이표를 신뢰해야 정확; 지식이 틀리면 오답.
- latency는 한 번의 CPU 실행·함수 호출만 측정. 사용자 즉시질문의 응답
  latency/비용과 동일 조건 비교 아님. 초기 시스템 로딩·대화 핸들 전체 시간 미포함.
- loop는 main verification_failed 경로만; toolseq/E60 ambiguous 등 다른
  불확실성 경로는 E66/E67에서 이득 없음 → 자동으로 쓰지 않음.
- `exact_task_solver` 외 다른 정보도구 없는 과제는 자기문답 이득 미검증.
- 새 테스트1개 추가 → 전체 **147 passed**.

## 4. 산출물

| 내용 | 경로 |
|---|---|
| E70 평가 | `src/hangul_core/e70_self_questioning_cross_task_eval.py` |
| E70 결과 | `results/hangul_core/e70_self_questioning_cross_task/summary.json` |
| 테스트 추가 | `tests/test_hangul_core_tool_protocol.py` (전체147 passed) |

