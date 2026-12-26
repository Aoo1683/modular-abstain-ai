# HANGUL-CORE E64: 발명한 원자 규칙을 도구 시퀀스 catalog에 결합

작성일: 2026-12-26 (KST), 새 목표 Round 61

## 0. 한 줄 결과

E58/E59의 원자 프로그램 가설 3개를 임시 도구로 승격하고, E61의 도구
시퀀스 catalog(5개 primitive)에 넣었다. 기존 도구 깊이≤3 공간에 없는
새 합성 타깃 35개에서, **발명 도구 포함 깊이2 탐색 21성공·오답0·보류14**
vs **기존 도구만 깊이3 기준선 11정답·3오답·21보류**.

### 결과 (35개 새 합성 타깃, 3예시+질문)

| catalog | 탐색 최대 깊이 | 성공 | 오답 | 보류 | 평균 도구호출 |
|---|---:|---:|---:|---:|---:|
| 기본 5도구만 | 3 | 11 | **3** | 21 | (측정 안함) |
| 기본 5 + 발명 3도구 | **2** | **21** | **0** | 14 | 116.71 |

- 발명 도구 포함이 성공11→21 (+10), 오답3→0.
- 기본 도구만으로도 11개는 “3예시와 우연히 맞는” 시퀀스가 정답/오답을 냈다.
  타깃 함수가 전체 공간에 없는 것과, 부분 예시에 맞는 후보가 없는 것은 다르다.
- 발명 도구 포함도 14개는 모호해 보류; 아직 active probe를 적용하지 않음.

## 1. 구현·설정

`src/hangul_core/e64_induced_tools_in_composition_eval.py`:

- `AtomicProgramInducer(depth3)`의 원자 가설 중 길이3이고 기본 5도구
  깊이≤3 공간에 없는 함수 3개를 선택:
  - `induced_rule_0`: program `('add1','mul2','if_eq_add1_0')`,
    values `(2,4,6,1,3,5,1)`
  - `induced_rule_1`: program `('add1','mul2','if_eq_add1_1')`,
    values `(2,4,6,2,3,5,0)`
  - `induced_rule_2`: program `('add1','mul2','if_eq_add1_2')`,
    values `(3,4,6,1,3,5,0)`
  - `ProgramToolPromoter(base_registry, inducer.atoms).promote(h)`로 ToolRegistry
    도구 등록; 각 handler는 실행시 program 재실행 및 validated values 검사.
- 확장 catalog = 5 primitive + 3 induced.
- 2도구 길이 합성에서 ≥1 induced를 쓰고, 그 함수가 기본5도구 깊이≤3
  공간에 없는 타깃 함수35개를 생성.
- 각 타깃에 seed64의 3예시·질문1개.
- `ToolSequenceComposer(registry, names, max_depth=2).solve(..., mode='memo')`:
  8^1+8^2=72 시퀀스 공간.
- baseline: `ToolSequenceComposer(base_registry, TOOL_NAMES, max_depth=3)`:
  5^1+5^2+5^3=155 시퀀스 공간.

## 2. 해석

- **발명한 규칙을 도구로 승격해 새 조합 탐색에 재사용**하는 실제 E2E 흐름:
  원자 프로그램 가설 → ToolRegistry 도구 → 도구 시퀀스 catalog → 새 합성
  타깃에 사용.
- 더 적은 depth(2 vs3)·더 작은 공간(72 vs155 계획)으로 더 많이 맞춤.
- 다만 이는 catalog에 발명 도구라는 새 표현력이 추가된 결과이며,
  “탐색 알고리즘이 더 똑똑해졌다”는 증거가 아니다.
- 기본 도구의 3오답은 3예시만으로 부족한 가설 선택을 보여줌 → active probe
  또는 안전한 abstain 정책의 필요성을 시사.

## 3. 한계

- 발명 규칙은 `add1,mul2,if_eq_add1_c` 계열 3개; 다른 함수·노이즈·더
  복잡한 조합은 미검증.
- E60에서 실제 세션에 승격된 491개 catalog 전체를 쓴 것이 아니라, 같은
  기구로 새 3개를 승격해 사용했다.
- 타깃35개는 2길이·확장도구 포함·기본 공간 밖으로 선택된 작은 집합.
- baseline의 11정답·3오답은 “함수 전체를 맞힌 것”이 아니라 3예시 일치
  후보가 query answer를 맞춘 경우; 공간에 없는 함수를 표현했다는 뜻이 아님.
- 14개 보류에 대한 active probe, 질문 비용, different seed는 미측정.
- 이 E64는 offline registry/composer 실험이며, Unified 대화·tool_events에는
  아직 연결하지 않았다.
- 전체 143 tests (E64 전용 unit test 미추가).

## 4. 산출물

| 내용 | 경로 |
|---|---|
| E64 평가 | `src/hangul_core/e64_induced_tools_in_composition_eval.py` |
| E64 결과 | `results/hangul_core/e64_induced_tools_in_composition/summary.json` |

