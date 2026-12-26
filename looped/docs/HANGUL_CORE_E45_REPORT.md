# HANGUL-CORE E45: affine 스케일 사다리 + 검증 가능한 방법 은행

작성일: 2026-12-26 (KST), 새 목표 Round 43

## 0. 한 줄 결과

앞선 질문(“추론코어를 광대하게 키우고 다양한 방법을 넣으면 고급 연산·언어로
이어질까?”)을 affine 과제에서 나누어 시험했다.

### 스케일 사다리 (E26 affine split, 2,500 steps, 3 seeds unless noted)

| 모델 | 파라미터 | held-out affine |
|---|---:|---:|
| tiny (E26, d64·2층) | 69,063 | **31.39%** |
| wide (E44, d128·8h·2층) | 269,191 | 28.51% |
| mega 탐색 (d256·FFN512·2층, seed0만) | 1,062,663 | **28.5%** |

→ affine에서는 **파라미터를 15배로 늘려도 held-out이 좋아지지 않았다.**
train은 tiny55%→wide·mega79~94%로 더 잘 외움.

### 검증 가능한 방법 은행 (기호적 후보열거)

| 방법 | 결과 |
|---|---:|
| 예시 2개로 49개 affine 후보 필터 → 유일한 해 | **100%** (E26 test 3,528예시) |
| 예시 1개만 줄 때 가능한 답 후보 수 | 평균 **6.232개** (1,000표본) |
| 질문이 이미 예시에 있는 경우 | 128/1,000, 그 답은 즉시 확정 |
| 질문이 미관찰이면 probe 1회 요청 후 확정 | **100%** (872표본) |

→ affine에서는 **스케일보다 “후보를 열거하고, 질문이 아닌 미관찰 상태의
관찰을 추가 요청하고, 검증하는 방법”이 결정적**이었다.

## 1. 구현·실험

`src/hangul_core/e45_affine_scale_methodbank_eval.py`:

### 스케일 사다리

- E26 tiny와 E44 wide의 공식 summary를 비교.
- d_model256·8h·FFN512·2층(1,062,663 params)을 같은 split·2,500 steps·seed0
  탐색 실행: test28.5%, train79.3%. 체크포인트는 저장하지 않음.
  → 공식적으로 저장된 결과는 tiny·wide 3 seeds; mega는 탐색 관찰.

### 방법 은행 — `affine_evidence.py`

- `affine_candidates(demo_before, demo_after)`: 49개 후보 `(a,b)` 중 예시와
  모두 일치하는 것.
- `affine_answer_candidates(...)`: 후보 함수들이 말하는 질문 답의 집합.
- `affine_probe_state(demo_before, query)`: 질문이 아니고 아직 관찰되지 않은
  상태 하나.
- 예시 1개만 주면 a=0..6 각각에 b가 하나씩 정해져 후보 함수7개. 질문이
  그 예시 입력이 아니면 가능한 답도7개(표본 평균6.232; 질문이 이미 예시에
  있는 경우가 포함되어서1 평균이 내려감).
- probe 상태의 관찰을 받으면 서로 다른 두 입력→출력 쌍이므로 mod7 field에서
  a,b가 유일하게 정해진다. 872개 미관찰 질문 표본 모두 1회 probe 후 100% 확정.

## 2. 해석 — “크기 vs 방법”

- D₇에서는 wide 스케일이 평균을 올렸다(E42/E43: 69.64→80.31%).
- affine에서는 69k→269k→1.06M로 키워도 held-out이 **31%→28.5%→28.5%** 로
  개선되지 않았다. train fitting만 상승했다.
- 반면 **알고리즘적 방법(후보열거·검증·능동 probe)** 은 같은 affine에서
  100%를 달성했다. 단 이것은 affine 함수족을 아는 사람이 후보를 열거한
  **기호적 방법**이며, 일반 함수귀납을 학습한 것은 아니다.
- 따라서 질문에 대한 정확한 답: **“용량 확대와 다양한 방법은 잠재력이 크지만,
  어느 하나만으로 고급 연산·고급 언어가 자동으로 생기지 않는다.”**
  스케일은 과제·데이터·귀납 편향이 맞을 때 효과적이고, 방법 은행은 그 자체로
  강한 추론 편향을 제공할 수 있다.
- “각양각색의 방법을 잔뜩” 넣을 때는 아래가 필요하다.
  1. **검증·선택**: 후보 답 일관성/외부 검증/앙상블 합의(E37/E39/E41)
  2. **능동 정보 요청**: 증거 부족 시 probe(E33/E34/E45)
  3. **정직한 보류**: 모순·불일치·불확실에서 답하지 않기(E18/E32)
  4. **스케일은 데이터·과제와 함께**: 작은 합성 데이터에 큰 모델은 과적합(E44)

## 3. 한계

- affine는 함수족이 affine로 고정되어 있고, 후보열거는 그 사전지식을 사용.
  일반 함수·자유로운 알고리즘 과제에 그대로 적용 불가.
- 스케일 사다리의 공식 비교는 tiny·wide 3 seeds뿐; mega 1M은 seed0 탐색이고
  체크포인트/summary에 정식 저장되지 않았음(이 보고서의 탐색 관찰).
- affine 한 split, 2,500 steps. 다른 modulus·layer/depth/head 조합·데이터
  스케일은 미시험.
- 방법 은행은 지금 affine 전용 기호 모듈. 한국어 대화·CLI에 연결되지 않았고,
  학습된 neural proposer와 결합하지도 않았다.
- “스케일이 크면 언어능력이 생긴다”를 직접 시험한 것이 아니다. 우리 모델은
  여전히 상태토큰용 Transformer이며 한국어 LM이 아니다.
- 테스트 1개 추가(affine evidence) → 전체 **115 passed**.

## 4. 다음 라운드

1. **method bank를 한국어 대화에 연결**: affine 후보열거/부분증거 probe를
   한국어 프롬프트로 감싸 “예시 1개면 후보·질문, 2개면 확정” 대화.
2. affine 후보열거를 neural proposer/verifier와 결합한 hybrid.
3. 더 큰 스케일은 데이터·과제 다양성을 함께 키우며 재시험.
4. gate·probe·후보열거를 병렬 실행 후 선택하는 “추론 방법 라우터”.

## 5. 산출물

| 내용 | 경로 |
|---|---|
| E45 평가 | `src/hangul_core/e45_affine_scale_methodbank_eval.py` |
| affine 증거·probe 함수 | `src/hangul_core/affine_evidence.py` |
| E45 결과 | `results/hangul_core/e45_affine_scale_methodbank/summary.json` |
| 테스트 | `tests/test_hangul_core_affine_evidence.py` (전체 115 passed) |
| scale 기준 | `results/hangul_core/e26_affine_induction/summary.json`, `e44_wide_affine/summary.json` |

