# HANGUL-CORE E41: validation 기반 gate threshold 선택 + affine 약한 seed의 합의 신호

작성일: 2026-12-26 (KST), 새 목표 Round 39

## 0. 한 줄 결과

### 1. threshold를 validation으로 고르기

E39 discovery split(`20261226`, 1,500 steps)의 threshold 결과에 **사전 규칙**
“coverage ≥ 70%인 것 중 validation accepted accuracy 최고”를 적용했다.

| threshold | validation coverage | validation accuracy |
|---:|---:|---:|
| 1 | 100% | 73.72% |
| **2** | **72.96%** | **90.56%** |
| 3 | 25.68% | 97.68% (coverage<70% → 제외) |

→ **threshold 2 선택**. 나머지 두 split `20261227`·`20261228`에서:

- 평균 coverage **87.41%**
- 답한 경우 정확도 **92.09%**
- (split별: 77.89%·85.15% / 96.94%·99.04%)

### 2. 약한 affine 3-seed에도 합의 신호가 있다

E26 affine held-out 12함수 test 3,528예시, 3 seeds:

| gate | coverage | 정확도 |
|---|---:|---:|
| 모든 예시 majority | 100% | 30.78% |
| **2/3 이상 동의** | **78.63%** | **37.09%** |
| **3/3 동의** | **36.82%** | **77.75%** |
| 3/3 모두 불일치 | 21.37% (754예시) | majority 정확도 **7.56%** |

- 개별 seed 정확도: 30.95% / 30.61% / 32.60%
- softmax 확률 평균 앙상블: 29.76%
- E26의 정확한 후보열거 해법은 100% (참고).

→ 전체적으로 약한 affine 모델도 **모든 seed가 동의한 부분집합에선 77.75%** 로,
약한 seed들 사이의 합의가 유용한 신뢰도 신호가 될 수 있음을 보여준다.
다만 여전히 exact solver의 100%에는 크게 못 미치며, coverage도 36.8%뿐이다.

## 1. E41 계산

`src/hangul_core/e41_gate_selection_affine_eval.py`:

- E39 `summary.json`에서 validation(discovery) split 결과를 읽어 위 규칙으로
  threshold 선택.
- 나머지 두 split의 해당 threshold 평균 coverage·accuracy 계산.
- E26 affine 저장 seed0–2 모델 로드, E26 held-out test 예시에 대한 예측을 모아
  `agreement_gate_summary` 실행.
- test는 threshold 선택에 사용하지 않았다(E39 discovery만 validation으로).

## 2. 해석

- E37/E39 gate에서 “2/3” threshold를 단순 사후 인상으로만 고른 것이 아니라,
  coverage 제약을 건 validation 선택 규칙으로도 같은 후보가 선택됐다.
  단 **이 규칙과 70% 문턱은 기존 E39 결과를 본 뒤 정한 분석적 선택**이므로
  완전한 사전등록은 아니다.
- affine E26은 seed 하나만으로는 31%, softmax 앙상블은 29.8%로 아직 약하지만,
  3 seeds가 모두 동의한 1,299예시에서는 77.75% 정확도를 보였다.
  3개 모두 불일치한 754예시는7.56%로 chance14.3%보다도 낮다.
  **불일치 그룹을 보류하는 것이 통계적으로 정당해 보인다.**
- 합의는 정답을 만들지는 못한다. 3/3 동의도22.25%는 틀리고, threshold2는
  coverage78.6%에서 정확도37.1%로 여전히 낮다. “합의=정답”이 아니다.
- E26의 exact affine solver(100%)와 비교하면, 신경코어의 문제는 여전히 남아
  있다. Gate는 상대적으로 믿을 만한 부분집합을 골라낼 뿐이다.

## 3. 한계

- threshold 선택은 E39 discovery split 결과를 이미 본 사후 절차이고,
  coverage≥70% 문턱도 임의. 독립 validation으로 재검증되지 않았다.
- E39는1,500 steps, E37은2,500 steps. heldout 평균92.09%는 E37 gate threshold2를
  쓴 E39 두 split의 기존 값과 동일하다.
- affine gate는 E26 단일 split·3 seeds·test 사후분석, held-out 12함수.
  threshold의 validation 선택 없음.
- n5/n6 3 seed는 모두100%라 gate가 전부 수용, 별도 이득 없음.
- seed ensemble은 3배 비용; 3 seeds는 독립성 보장 없음.
- gate는 여전히 오프라인 분석이며 CLI/대화 runtime에는 연결하지 않았다.
- 이 실험은 새 training을 하지 않고 기존 E39/E26 결과의 사후 분석이다.
  전용 신규 테스트는 없어 전체 112 passed 그대로.

## 4. 다음 라운드

1. **affine gate의 진짜 validation threshold/앙상블 runtime 결합**.
2. 합의 게이트를 CLI에 연결: “2/3 동의 시 답, 불일치 시 보류” 응답.
3. D₇ 안정성: architecture/curriculum.
4. n5/n6 seed ensemble은 모두100%여서 우선순위 낮음.
5. 다중 split의 완전한 사전등록 validation 실험.

## 5. 산출물

| 내용 | 경로 |
|---|---|
| E41 평가 | `src/hangul_core/e41_gate_selection_affine_eval.py` |
| E41 결과 | `results/hangul_core/e41_gate_selection_affine/summary.json` |
| E39 원자료 | `results/hangul_core/e39_multisplit_agreement_gate/summary.json` |
| E26 affine seed | `results/hangul_core/e26_affine_induction/` |
| 전체 테스트 | 112 passed |
