# HANGUL-CORE E42: 더 넓은 2층 D₇ 코어 — 평균 +7.65%p, seed 분산 감소

작성일: 2026-12-26 (KST), 새 목표 Round 40

## 0. 한 줄 결과

D₇(이동·반사)에서 아키텍처 폭을 키워 보았다.
기존 69,063 파라미터(d_model64·4 heads·FFN128·2층)를
**269,191 파라미터(d_model128·8 heads·FFN256·2층)** 로 확대.
같은 E27 split(train10/test4)·1500 steps·seeds0–2에서:

| seed | base 69k (1500) | **wide 269k (1500)** | 차이 |
|---:|---:|---:|---:|
| 0 | 89.29% | 62.33% | -26.96%p |
| 1 | 38.44% | 63.18% | +24.75%p |
| 2 | 57.91% | 83.08% | +25.17%p |
| **mean** | **61.88%** | **69.53%** | **+7.65%p** |
| 표준편차 | 20.95%p | **9.59%p** | — |

- train 정확도는 wide 3 seeds 모두 100%.
- wide의 seed별 최소62.33%·최대83.08%.
- wide 3-seed 합의 gate:
  - threshold2 coverage87.41%·정확도83.66%
  - threshold3 coverage42.86%·정확도97.02%
  - 모두 불일치12.59%, majority 정확도27.70%

→ **스케일이 D₇ held-out 평균을 올리고 seed 편차를 줄였다.** 다만 최고였던
seed0는 하락했고 여전히 안정적 해결은 아니다.

## 1. 설정

`src/hangul_core/e42_wide_d7_eval.py`:

- D₇ E27 split: train10 / test4, train2,940 / test1,176.
- `InContextPermutationCore(n_states=7, max_pos=5, d_model=128,
  n_heads=8, d_ff=256, n_layers=2)` → **269,191 파라미터**.
- 1,500 steps, batch128, Adam lr1e-3, seeds0–2, dropout0.
- 동일 조건의 base 참고: E30 split `20261226` 1500-step
  개별 89.29/38.44/57.91%, mean61.88%, std20.95%p.

### checkpoint config 보강

wide 모델을 저장·재로드하려면 아키텍처 치수를 config에 남겨야 했다.
`InContextPermutationCore`에 `n_heads`, `d_ff`, `n_layers`를 속성으로 저장하고
`save`/`load`에 포함했다. 기존 checkpoint에는 키가 없으므로
`cfg.get("n_heads",4)` 등으로 기본값 복원 — E22~E41 체크포인트 호환 유지.
wide seed0 체크포인트 복원 및 정확도 테스트 추가.

## 2. 결과

- 기본 모델은 seed0이 매우 높았지만 seed1·2가 낮았다(평균61.88).
- wide 모델은 seed0이62.33로 내려갔지만 seed1이63.18, seed2가83.08로 크게
  올라 **평균69.53%**. 표준편차20.95→9.59%p.
- train accuracy 100% → underfit보다 일반화 변동 문제.
- wide 3-seed gate는 여전히 유용: 3/3 동의97.02%(coverage42.86%),
  모두 불일치인12.59%는 majority 정확도27.70%.
- base의 E37/E39 gate threshold2는 coverage/accuracy의 tradeoff가 있었는데,
  wide에서는 threshold2 accuracy83.66%로 base-wide 평균69.53보다 높다.

## 3. 해석

- **“추론코어의 힘을 지속적으로 강화”**: 파라미터 수를 약3.9배로 늘리는 것만으로
  같은 데이터·예산에서 D₇ held-out 평균과 seed 안정성이 개선됐다.
  이는 아키텍처 용량이 현재 병목 중 하나라는 증거.
- 동시에 **여전히 100%는 아니다.** wide도 seed0 62% 등 오류가 크고,
  seed 편차는 줄었지만 남아있다.
- 4층 d128 모델 탐색(534k, seed1 54.34%)은 2층 wide(seed1 63.18%)보다
  낮았음 — “크게만 만들면 된다”가 아니고 깊이/폭 tradeoff가 있다(탐색적
  prototype, 정식 저장 결과 아님).
- wide는 파라미터3.9배·추론비용 증가. 정확한 candidate solver100%보다는 여전히
  낮다.

## 4. 한계

- D₇·한 split·3 seeds·1,500 steps만. 다른 split·장기 학습·외부 검증 없음.
- wide 설정은 seed1에서 아이디어를 본 뒤0·2를 시험한 탐색적 확장.
- 2층 wide만 정식. 4층·d128/d256 등 더 체계적 grid 없음.
- affine(49함수)에 wide를 적용하지 않았다.
- E30 base 값과 비교했지만 wide와 base seed0 결과 방향이 달라
  “평균 이득”이 seed별 성능 보장은 아니다.
- gate 분석은 사후분석. wide gate를 runtime/CLI에 연결하지 않음.
- 전체 테스트 113 passed (wide checkpoint config roundtrip 테스트1개 추가).

## 5. 다음 라운드

1. wide를 여러 split·longer steps에서 재검증, affine에도 적용.
2. wide + dropout/regularization, multi-seed gate runtime.
3. D7 architecture 더 체계적으로(depth/width/heads) 탐색.
4. 한국어 대화/CLI에 wide 모델을 넣을 수 있는지 (n5/n6 wide core도).

## 6. 재현 명령

```powershell
cd C:\looped
.venv-rocm\Scripts\python.exe -m hangul_core.e42_wide_d7_eval
.venv-rocm\Scripts\python.exe -m pytest -q
```

## 7. 산출물

| 내용 | 경로 |
|---|---|
| E42 wide D₇ 평가 | `src/hangul_core/e42_wide_d7_eval.py` |
| wide 체크포인트·결과 | `results/hangul_core/e42_wide_d7/seed{0,1,2}.pt`, `summary.json` |
| architecture config 저장·복원 | `src/hangul_core/permutation_induction.py` |
| 테스트 | `tests/test_hangul_core_wide_d7_induction.py` (전체 113 passed) |

