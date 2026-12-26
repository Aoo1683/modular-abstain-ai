# HANGUL-CORE E44: wide 확대는 affine 함수귀납에는 전이되지 않았다

작성일: 2026-12-26 (KST), 새 목표 Round 42

## 0. 한 줄 결과

E42·E43에서 D₇ (이동/반사)에는 wide 모델(269,191 파라미터)이 평균·안정성을
크게 올렸다. 같은 wide를 더 어려운 **E26 affine 49함수 과제**에 적용했다.

- E26 tiny(69,063 params) held-out: **31.39%** (3 seeds 평균)
- E44 wide(269,191 params) held-out: **28.51%** (3 seeds 평균) → **오히려 하락**
- train: wide 82.4–93.7%로 tiny(53–55%)보다 훨씬 잘 외움
- gate: 3/3 동의 coverage36.68%·정확도71.72% (tiny gate 36.82%·77.75%)

**“모델을 크게 하면 추론코어가 강해진다”는 D₇의 성공을 affine에 일반화할 수 없다.**
affine 함수족에는 다른 귀납 편향·표현·학습 신호가 필요하다.

## 1. 설정

`src/hangul_core/e44_wide_affine_eval.py`:

- E26 affine split: train37함수/held-out12함수, train10,878/test3,528예시.
- config: d_model128·8 heads·FFN256·2층, 269,191 params, 2,500 steps,
  batch128, Adam lr1e-3, seeds0·1·2.
- dropout0.
- 비교: E26 tiny 69,063 params·같은 split·2,500 steps·같은 seeds.

## 2. 결과

| seed | E26 tiny test | **E44 wide test** | wide train |
|---:|---:|---:|---:|
| 0 | 30.95% | 28.49% | 93.0% |
| 1 | 30.61% | 28.68% | 82.4% |
| 2 | 32.60% | 28.37% | 93.7% |
| mean | **31.39%** | **28.51%** | — |

- wide train accuracy가 tiny(53–55%)보다 훨씬 높아 capacity는 늘었지만
  held-out은 개선되지 않았다 → 더 강한 과적합.
- wide gate:
  - 2/3 동의 coverage82.23%·정확도34.64%
  - 3/3 동의 coverage36.68%·정확도71.72%
- E26 tiny gate (E41): 3/3 coverage36.82%·77.75%.
  wide 쪽이 더 약하다.
- exact affine 후보열거 해법: 100% (같은 문제 기준선).

### 추가 탐색 (비공식)

- wide + dropout0.2, seed0 2500 steps: test30.2% — tiny 30.95%보다 여전히 낮음.
  정식 폴더에는 포함하지 않았음.
- wide, 2500 steps에서 train이93%까지 올라가지만 test는28–29%로 정체.

## 3. 해석

- E43 wide의 D₇ 성공이 affine엔 generalize되지 않는다.
  D₇는 두 예시에서 이동/반사의 차·합 구조를 배울 수 있었지만,
  affine의 mod-7 곱셈/역원/기울기 관계는 단순 sequence Transformer에
  아직 귀납되지 않는다.
- parameter 증가는 train fitting을 높였지만 **일반화 압력(귀납 편향)**을
  키우지 못했다. 모델 크기 자체보다 task-specific structure가 필요하다.
- wide의 seed 합의 gate도 여전히 유용하지만 tiny보다 낮다: 합의 신호는
  아키텍처·seed 조건에 종속적이다.

## 4. 한계

- E26 한 split·3 seeds·2,500 steps. validation split 없음.
- wide config가 D₇에서 성공한 것을 그대로 사용. affine-specific architecture
  탐색·feature engineering·curriculum을 하지 않았다.
- dropout wide는 seed0 한 번만 탐색, 정식 결과 아님.
- exact solver baseline은 함수족(affine)을 아는 사람이 후보 열거한 것.
- gate 분석은 사후분석.
- E44 전용 테스트 없음, 전체 114 passed 유지.

## 5. 다음 라운드

1. **affine에 맞는 귀납 편향**: mod-7 relation feature, bilinear/pairwise,
   multi-step/neural algorithmic structure.
2. **curriculum**: D7 → affine transfer(E28)와 wide를 결합.
3. D₇ wide를 더 긴 학습·다른 dropout과 결합; affine에는 적용해 보기.
4. gate를 runtime CLI에 연결.

## 6. 산출물

| 내용 | 경로 |
|---|---|
| E44 wide affine 평가 | `src/hangul_core/e44_wide_affine_eval.py` |
| 체크포인트·결과 | `results/hangul_core/e44_wide_affine/seed{0,1,2}.pt`, `summary.json` |
| E26 tiny 기준 | `results/hangul_core/e26_affine_induction/summary.json` |

