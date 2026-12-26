# HANGUL-CORE E67: 혼합 과제(원자 프로그램 계열)에서의 자기문답 — 기각

작성일: 2026-12-26 (KST), 새 목표 Round 64

## 0. 한 줄 결과

E66은 도구시퀀스 계열 모호 타깃에서 자기문답이 질문을 줄이지 못해 기각됐다.
후속 가설: **과제가 원자 프로그램 계열**이면 1단계 도구시퀀스 탐색이
inconsistent/오답을 내고, 2단계 원자 프로그램 가설이 유일답을 줄 수 있다.

원자 프로그램 계열 타깃 200개로 시험 결과: union 자기문답은 질문 전
**7/200 정답**, 193개 `needs_probe`; 기준선은 질문 10회로 51정답·52오답.
**질문 감소·성공 기준 모두 기각**. 다만 union은 단일 도구시퀀스의 오답
52개를 차단(수락된 오답 0)하는 안전성은 보였다.

## 1. 대상과 기준선

- 타깃: non-affine 원자 프로그램 함수 중 200개(seed67),
  임의 3예시 + 질문1개.
- **single-sequence + immediate-question 기준선**:
  - 기본 5도구 깊이≤3 시퀀스 탐색.
  - decided 답 → 즉시 답(질문 없음).
  - ambiguous → active probe 1회 질문 후 재탐색.
  - inconsistent → answer=None abstain.
- **self-questioning union**: base toolseq 후보 + atomic program 후보의
  합집합; union singleton일 때만 답; 아니면 needs_probe.

### 결과 (n=200)

| 방식 | 정답 | 오답 | 질문 | 보류/미해결 |
|---|---:|---:|---:|---:|
| single seq. 기준선: initial decided | 45 | **50** | 0 | — |
| single seq. 기준선: ambiguous→probe | 6 | 2 | **10** | 2 |
| **기준선 합계** | **51** | **52** | **10** | 95 inconsistent +2 |
| self-question union, 질문 전 | **7** | **0** | 0 | **193 needs_probe** |

- 기준선은 decided 95개(45정답·50오답), ambiguous10개,
  inconsistent95개.
- union 자기문답은 질문 전 7개만 정답; 나머지193개는 질문 필요.
- union은 base의 오답50개(및 probe 후 오답2)를 안전하게 차단했지만,
  “질문을 줄여 더 많이 해결”이라는 기준에서는 크게 못 미침.

## 2. 판정

- **질문 감소 기각**: baseline 질문10회 vs loop는 최소193개에 질문 필요.
- **성공/오답 기준도 기각**: 질문 전 성공7 vs 기준선51.
- union은 보수적 안전장치로 유용(오답52→0)하나, 자기문답이 새로운 정보를
  만들지 않으면 대부분 `needs_probe`로 남는다는 E66 결론을 재확인.
- 다음 가설: 내부 자기문답이 이득을 내려면 **새 정보를 주는 하위 도구·관찰**
  이어야 하고, 단순히 다른 가설공간을 union하는 것으로는 부족.

## 3. 구현

`src/hangul_core/e67_mixed_family_self_questioning_eval.py`
→ `results/hangul_core/e67_mixed_family_self_questioning/summary.json`.

- 기존 `AtomicProgramInducer`·`ToolSequenceComposer`·`ToolSequenceDialogue`의
  active probe chooser 재사용.
- 새 코드 경로 없이 평가만 수행; 전체 테스트146 passed 유지.

## 4. 한계

- 원자 프로그램 계열 타깃200개 한정; 함수공간 depth≤3·Z7.
- baseline의 “즉시 질문”은 ambiguous10에만 질문하고 decided/inconsistent는
  “즉시 답/보류”로 정의했다. truly optimal baseline은 아님.
- Union 방식은 서로 다른 가설군을 모두 가능성으로 포함하므로 지나치게
  보수적일 수 있음. 확률·신뢰도 가중 결합은 하지 않았다.
- 193 needs_probe 이후의 질문 수·성공률 시나리오는 미평가.
- wall-clock latency 측정은 없음; call units는 E66에서 별도 기록.
- 전체146 tests(신규 테스트 없음).

## 5. 산출물

| 내용 | 경로 |
|---|---|
| E67 평가 | `src/hangul_core/e67_mixed_family_self_questioning_eval.py` |
| E67 결과 | `results/hangul_core/e67_mixed_family_self_questioning/summary.json` |

