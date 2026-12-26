# HANGUL-CORE E43: wide D₇ 코어 3-split 재현 — 평균 80.31% vs base 69.64%

작성일: 2026-12-26 (KST), 새 목표 Round 41

## 0. 한 줄 결과

E42에서 한 split에서 wide 2층 모델이 좋아 보였다. E43은 E30의 나머지 두
split에 같은 wide 모델을 적용해 재현했다.

- wide: d_model128·8 heads·FFN256·2층, **269,191 파라미터**
- same E30 splits × seeds0–2, 1,500 steps, dropout0

| split seed | wide seed0·seed1·seed2 | wide 평균 | base 평균(1500) | 차이 |
|---:|---|---:|---:|---:|
| 20261226 (E42) | 62.33 / 63.18 / 83.08% | **69.53%** | 61.88% | +7.65%p |
| 20261227 | 89.63 / 53.40 / 94.56% | **79.20%** | 59.86% | **+19.33%p** |
| 20261228 | 97.53 / 90.39 / 88.69% | **92.21%** | 87.19% | +5.02%p |
| **9-run mean** | — | **80.31%** | 69.64% | **+10.67%p** |

- wide 9-run std **15.30%p** vs base 22.95%p.
- **세 split 모두에서 wide가 평균을 올렸다.**
- wide 3-seed gate (3 split 평균):
  - 2/3 동의: coverage **93.76%**, 정확도 **92.22%**
  - 3/3 동의: coverage **57.03%**, 정확도 **98.97%**
- wide 평균80.3%는 여전히 100%는 아니고 seed 최저53.4%도 존재.

## 1. 설계

`src/hangul_core/e43_wide_d7_multisplit_eval.py`:

- E30 split seeds `20261226`, `20261227`, `20261228`: D7 train10/test4.
- E42 `20261226` 결과/체크포인트는 재사용.
- `20261227`, `20261228`에서 seed0–2 wide 모델 학습:
  - `InContextPermutationCore(n_states=7, max_pos=5, d_model=128,
    n_heads=8, d_ff=256, n_layers=2)` 269,191 params
  - 1,500 steps, batch128, Adam lr1e-3, dropout0.
- 각 split test 1,176예시.
- E30 base 1,500-step 결과를 reference로 사용.
- wide 3 seeds 예측으로 agreement gate도 계산 (`gate.json`).

## 2. 결과

### split별

| split | wide mean | base mean | delta |
|---:|---:|---:|---:|
| 20261226 | 69.53% | 61.88% | +7.65%p |
| 20261227 | 79.20% | 59.86% | +19.33%p |
| 20261228 | 92.21% | 87.19% | +5.02%p |

### 종합

- 9-run average: **80.31%**, std15.30%p
- base 9-run average: 69.64%, std22.95%p
- wide seed별 최저53.40%, 최고97.53%

### wide 합의 gate (3 split 평균)

| threshold | mean coverage | mean accepted accuracy |
|---|---:|---:|
| 2/3 | 93.76% | 92.22% |
| 3/3 | 57.03% | 98.97% |

- split별로 2/3 gate accuracy 83.66/94.2/98.8%, 3/3 97.0/100/99.9% 수준.
- wide에서 seed 동의율이 높아져 gate가 답할 수 있는 범위도 커졌다.

## 3. 해석

- E42의 wide 이득이 한 split의 우연이 아니었다: **세 split 모두에서 평균이
  상승**했고 9-run 평균 +10.67%p, 표준편차 감소.
- “추론코어의 힘을 지속적으로 강화”에 대한 긍정적 evidence:
  같은 데이터·예산에서 모델 폭(용량) 확대가 D₇ 함수귀납을 개선하고 seed
  불안정성도 완화했다.
- 동시에 wide도 평균80.3%로 affine exact solver100% 같은 완전 해결은 아니고,
  seed 최저53.4% 등 실패 케이스도 남는다. split26 seed0은 base보다 낮았다.
- Gate는 wide에서도 유용: 2/3 동의로 93.8% coverage를 얻으면서 정확도92.2%.

## 4. 한계

- E30과 같은 3 split×3 seeds·1,500 steps. 완전히 새로운 split은 아니다.
  모든 split이 같은14개 D7 함수에서 나온 겹치는 분할이다.
- wide 설정은 E42에서 seed1 한 점을 본 탐색적 선택. 체계적 grid search나
  독립 검증 hyperparameter 선택은 아니다.
- 2층 wide만 정식. depth/width 조합 더 탐색하지 않음.
- 더 긴 학습, dropout와의 결합, affine 전체로의 확장은 미시험.
- wide는 파라미터3.9배·추론 비용 증가. 3-seed ensemble도3배.
- gate 분석은 사후분석이며 runtime/CLI에 연결하지 않았다.
- wide 모델은 E31/E34 한국어 대화에 아직 쓰이지 않는다(n5/n6 한국어 모델은
  기존 64-dim). 
- 전체 테스트 114 passed (E43 wide checkpoint load 테스트1개 추가).

## 5. 다음 라운드

1. **wide + 더 긴 학습: 2500steps**에서 재평가, split26의 underperformance 확인.
2. wide를 **affine 49함수**에도 적용(31%→?).
3. wide를 n5/n6 한국어/대화에 적용 가능한지(더 큰 core로 100% 유지? 비용).
4. depth/width/head/dropout 체계적 탐색과 validation 비교.
5. gate runtime 연결.

## 6. 재현 명령

```powershell
cd C:\looped
.venv-rocm\Scripts\python.exe -m hangul_core.e43_wide_d7_multisplit_eval
.venv-rocm\Scripts\python.exe -m pytest -q
```

## 7. 산출물

| 내용 | 경로 |
|---|---|
| E43 wide multi-split 평가 | `src/hangul_core/e43_wide_d7_multisplit_eval.py` |
| E43 요약 | `results/hangul_core/e43_wide_d7_multisplit/summary.json` |
| E43 wide gate | `results/hangul_core/e43_wide_d7_multisplit/gate.json` |
| wide 체크포인트 | `results/hangul_core/e43_wide_d7_multisplit/split{20261227,20261228}_seed{0,1,2}.pt` |
| 테스트 | `tests/test_hangul_core_wide_d7_induction.py` (전체 114 passed) |

