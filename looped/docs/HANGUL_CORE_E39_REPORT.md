# HANGUL-CORE E39: seed 합의 게이트 3-split 재현 — 2/3 동의 91.6%·coverage82.6%

작성일: 2026-12-26 (KST), 새 목표 Round 37

## 0. 한 줄 결과

E37의 D₇ seed 합의 게이트는 E27 한 split의 사후분석이었다. E39에서 E30의
**3개 split × seeds0–2 (1500 steps, 9모델)**을 다시 학습해 같은 threshold를
적용했다.

- 개별 seed 정확도 평균 **69.64%** (E30 값 그대로 재현)
- softmax 앙상블 평균 **86.71%**
- **2개 이상 seed 동의**: 평균 coverage **82.60%**, 동의 표본 정확도 **91.58%**
- **3개 모두 동의**: 평균 coverage **36.90%**, 정확도 **98.05%**
- 3개 모두 불일치한 표본은 평균 17.40%, 그들 majority 정확도 약 **30.3%** →
  보류가 합리적
- 전체 답변 majority 정확도 81.41%

→ E37의 “동의가 강할수록 더 정확” 신호가 다른 split에서도 대체로 재현됐다.
그러나 threshold 2/3은 E37의 사후분석에서 나온 것이며, 여전히 D7 한 함수족·
작은 실험이다.

## 1. 설계

`src/hangul_core/e39_multisplit_gate_eval.py`:

- E30과 같은 split seeds `20261226, 20261227, 20261228`.
- 각 split: D7 train10/test4, 같은 Transformer(69,063 params), dropout0,
  1,500 steps, seeds0·1·2 → 총 9모델.
- 각 split의 test 예측 3개를 모아 `agreement_gate_summary`로 threshold별
  coverage·accepted accuracy 계산.
- E37에서 사용한 threshold 2/3을 그대로 적용. 새 hyperparameter 탐색·test
  기반 threshold 선택 없음.
- split별 individual 평균은 E30과 같은 값으로 재현(예: 전체 69.642857%).

## 2. 결과

### split별 (3 seeds)

| split seed | 개별 평균 | softmax 앙상블 | 2/3 동의 coverage·정확도 | 3/3 동의 coverage·정확도 | 모두 불일치 |
|---:|---:|---:|---:|---:|---:|
| 20261226 | 61.88% | 82.57% | 72.96% · 90.56% | 25.68% · 97.68% | 318예시 · 28.30% |
| 20261227 | 59.86% | 78.83% | 77.89% · 85.15% | 19.30% · 96.48% | 260예시 · 30.00% |
| 20261228 | 87.19% | 98.72% | 96.94% · 99.04% | 65.73% · 100.00% | 36예시 · 50.00% |
| **mean** | **69.64%** | **86.71%** | **82.60% · 91.58%** | **36.90% · 98.05%** | 17.40% · ~30.3% |

### threshold별 mean

| threshold | mean coverage | mean accuracy_on_accepted | accuracy range across splits |
|---:|---:|---:|---:|
| 1 (majority all) | 100% | 81.41% | 72.96–97.53% |
| 2 (≥2/3 agree) | 82.60% | 91.58% | 85.15–99.04% |
| 3 (3/3 agree) | 36.90% | 98.05% | 96.48–100% |

## 3. 해석

- E37에서 관찰한 “2/3 majority만 답하면 정확도가 오른다”는 신호가 세 split에서
  모두 나타났다. 2/3 gate는 평균 82.6%를 답하면서 91.58% 정확도로,
  모든 예시에 대한 majority(81.41%)·softmax ensemble(86.71%)보다 높다.
- 3/3 동의는 36.9%만 답하지만 98.05% 정확도로 보수적 선택.
- 모두 불일치인 17.4%는 majority로도 30.3%만 맞아 **답하지 않는 것이 합리적**.
- 즉 seed disagreement는 실제로 유용한 uncertainty 신호다. 그러나 이는
  “3 seed 합의면 확실”이 아니다: 3/3 동의도 E37에서는 98.06%,
  E39 평균98.05%로 1.95% 오류가 남고, 저성능 split에서는95%대도 있다.
- E37에서 정확도가 높았던 split 20261228은 3/3 동의 coverage65.7%까지
  올라갈 만큼 seed들이 일치했다. gate 성능은 split 난이도와 연동된다.

## 4. 한계

- D₇ (14함수)만, 3 split×3 seed. 다른 함수족·affine 전체·더 큰 데이터에서 검증 없음.
- split seeds는 E30과 같아 완전히 독립적인 새 split은 아니다. E37의 split 20261226도
  포함. 다만 E37에서 정한 threshold를 그대로 적용했다.
- threshold 2/3는 E37 한 split 사후분석에서 나온 것이라 엄격한 사전등록은 아니다.
- 학습 예산은 1500 steps (E37은 2500). 같은 seed도 step 수에 따라 정확도·동의가
  달라질 수 있다.
- 세 seed 모두 불일치한 20261228 split의 36예시 majority 정확도50%처럼, “불일치=틀림”
  은 아니다. gate는 보류할 뿐 정답을 만들지 못한다.
- n5/n6 3seeds는 모두100%였으므로 gate가 전부 수용; 이득/비용 측면에서 의미 없음.
- 앙상블은3배 inference 비용. seed 3개의 독립성 보장 없음.
- E39 gate는 오프라인 분석이며 대화/추론 runtime에 아직 통합되지 않았다.
- 테스트는 기존 `ensemble_gate` 테스트 재사용, 전체 111 passed 그대로.

## 5. 다음 라운드

1. **validation split에서 threshold 선택**: E37 gate threshold를 별도 validation으로
   고르고 test에서 평가.
2. gate를 실제 추론 runtime/대화에 연결 (응답 보류, “확실하지 않음”).
3. affine 전체에 대한 multi-seed gate/다중 split.
4. 한국어 표현 변형 확장·자유 문장 파서 개선.
5. D₇ seed 불안정성 자체를 줄일 architecture/curriculum 연구.

## 6. 재현 명령

```powershell
cd C:\looped
.venv-rocm\Scripts\python.exe -m hangul_core.e39_multisplit_gate_eval
.venv-rocm\Scripts\python.exe -m pytest -q
```

## 7. 산출물

| 내용 | 경로 |
|---|---|
| E39 multi-split gate 평가 | `src/hangul_core/e39_multisplit_gate_eval.py` |
| E39 결과 | `results/hangul_core/e39_multisplit_agreement_gate/summary.json` |
| 합의 게이트 helper | `src/hangul_core/ensemble_gate.py` |
| E37 단일 split 결과 | `results/hangul_core/e37_agreement_gate/summary.json` |
| 전체 테스트 | 111 passed |

