# HANGUL-CORE E68: 정보를 주는 내부 도구를 부르는 자기문답 (양성 사례)

작성일: 2026-12-26 (KST), 새 목표 Round 65

## 0. 한 줄 결과

E66·E67은 같은 관찰을 다른 가설공간으로 재계산하는 자기문답은 질문을 줄이지
못함을 보였다. E68은 **정보를 실제로 주는 내부 도구**가 있으면 자기문답이
사용자 질문을 줄일 수 있음을 검증했다.

main 5과제 OOD 2,176예시:

| 항목 | 결과 |
|---|---:|
| main 직접(교차검증 포함) 해결 | 2,137 |
| 검증 실패 → informative self-question | **39** |
| 실패 중 내부 도구로 정답 | **39 / 39** |
| 오답 / 무응답 | **0 / 0** |
| 실패당 평균 tool event | 1.0 |
| 기준선: 즉시 사용자 질문 | **39회** |
| 자기문답: 사용자 질문 | **0회** |
| 절감 질문 | **39회** |
| 전체 OOD 처리 elapsed | **1.63초** (측정값, 단일 CPU 실행) |

- 실패는 모두 `bracket_depth` 39건.
- 하위 질문의 답을 주는 내부 도구: `exact_task_solver`
  (지식 팩 전이표를 직접 시뮬레이션).

## 1. 경로

`UnifiedDialogueManager.handle`:
1. main 신경/검증기가 `verification_failed` 반환
2. 사용자에게 묻지 않고 ToolSelector(`main_verification_failed`)이
   `exact_task_solver(task=bracket_depth, prompt=원문)` 호출.
3. tool_result를 받아 `tool_answer`로 답. 정확한 지식 전이표 계산이라고 출처 명시.
4. 도구도 실패할 때만 answer=None “모르겠습니다”.

E68 평가:
`src/hangul_core/e68_informative_tool_self_questioning_eval.py`
→ `results/hangul_core/e68_informative_tool_self_questioning/summary.json`.

- 모든 2,176 OOD prompt를 Unified.handle로 처리.
- intent 분포 `solve=2137`, `tool_answer=39`, `other=0`.
- 실패 39건 answer==gold 39, wrong0, no_answer0.
- 실패 39건의 tool_events 길이 합/39 = 1.0.
- baseline 즉시 사용자 질문=39, self-question user question=0.

## 2. 해석

- **긍정**: 정보원이 있는 자기문답은 질문 39→0, 정답39/39. 정보이득이
  실제로 있는 경우에는 반증 우선 루프가 유용하다.
- E66(질문12→12), E67(질문10→최소193, 성공7)과 대비:
  “다른 가설공간으로 같은 증거를 재계산”하는 것은 정보가 없고,
  `exact_task_solver`처럼 **새 계산 결과를 주는 도구**를 불러야 질문이 줄어든다.
- E50·E57에서 이미 구현한 흐름을 자기문답 관점의 양성 대조군으로 재검증.
  새 알고리즘 추가라기보다, E66/E67의 음성 결과와 결합해 **정보이득의 필요조건**을
  확인한 실험.

## 3. 한계

- 실패 39건은 모두 bracket_depth; 다른 task는 검증 실패가 없어 정보도구
  자기문답 사례가 없음.
- baseline “즉시 사용자 질문 39회”는 가정적 기준선이며 사용자가 답하는 시간/
  정확도 비용은 측정하지 않았다.
- 1.63초는 전체 OOD 처리 시간이며 default `cross_verify_main=True` 때문에
  2,137 solve에도 exact_task_solver 교차검증이 호출된 시간을 포함; 실패 39건만의
  latency 또는 즉시질문 대비 지연 비교는 아님.
- exact_task_solver의 정확성은 지식 팩 전이표에 의존(지식이 틀리면 도구도 틀림).
- 이 흐름은 E50/E57 기존 구현을 재사용; 새 loop class 경유는 아니다.
- 전체146 tests 유지(평가 스크립트만 추가).

## 4. 산출물

| 내용 | 경로 |
|---|---|
| E68 평가 | `src/hangul_core/e68_informative_tool_self_questioning_eval.py` |
| E68 결과 | `results/hangul_core/e68_informative_tool_self_questioning/summary.json` |

