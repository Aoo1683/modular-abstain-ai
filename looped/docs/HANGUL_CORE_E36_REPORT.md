# HANGUL-CORE E36: validation 함수 기반 early stopping — test 누수 없이 시도, 개선 없음

작성일: 2026-12-26 (KST), 새 목표 Round 34

## 0. 한 줄 결과

E30에서 D₇ 성능이 seed·split에 따라 크게 흔들렸기 때문에, E36에서는
test를 보지 않고 **validation 함수**로 checkpoint를 고르는 절차를 시험했다.

- E27 D7 split의 train10 중 이동1 `(1,6)` + 반사1 `(6,1)`을 validation으로 분리
  → **train8 / val2 / test4**
- 250 step마다 val을 평가해 최고 val checkpoint 선택, test는 선택에 미사용
- 3 seeds 평균:
  - **val-selected test 32.11%**
  - 최종 step test 33.73%
  - oracle-best test step(진단 전용) 33.90%

early stopping이 평균을 개선하지 못했다. 또한 train 함수가 10개→8개로 줄어
절대치는 E27(2,500 steps 평균63.1%)보다 낮다. 이 실험은 **같은 train8 조건
안에서 선택 방법의 효과만** 본다.

## 1. 설계

`src/hangul_core/e36_validation_early_stop_eval.py`:

- E27 `dihedral_split(p=7, train_count=10, seed=20261226)`의 train10/test4 사용.
- train10에서validation용으로 `(1,6)`(shift)과 `(6,1)`(reflection)을 고정 분리.
  - train8: shifts (1,5),(1,3),(1,0),(1,4), reflections (6,6),(6,0),(6,5),(6,2)
  - val2: `(1,6)`, `(6,1)`
  - test4: E27 held-out `(1,1),(6,4),(6,3),(1,2)`
- train 2,352 / val 588 / test 1,176 에피소드.
- 같은 69,063-param Transformer, dropout0, 2,500 steps, Adam lr1e-3, seeds0–2.
- 250 step마다 val·test를 평가하되 **선택은 val 최고값**만 사용 (동률은 이른 step).
- test 결과와 oracle-best test step은 사후 진단에만 기록하고 선택에는 쓰지 않았다.

## 2. 결과

| seed | best val accuracy | 선택 step | val-selected test | 최종 step test | oracle-best test (진단) |
|---:|---:|---:|---:|---:|---:|
| 0 | 62.24% | 2,500 | 61.82% | 61.82% | 61.82% |
| 1 | 27.04% | 2,250 | 20.24% | 20.41% | 20.49% |
| 2 | 20.07% | 500 | 14.29% | 18.96% | 19.39% |
| mean | 36.45% | — | **32.11%** | **33.73%** | **33.90%** |

- seed0·1은 val 최고가 최종 부근이어서 early stopping과 final이 거의 같다.
- seed2는 val 최고 at500을 선택했지만 test14.29%로 final18.96%보다 낮았다.
- val·test의 snapshot별 Pearson 상관은 30쌍에서 **0.992**로 높았다.
  즉 val은 “학습 진행 상태”를 대체로 잘 반영했지만, **최고 val 하나를 고르는
  것이 최종 step보다 낫지는 않았다.**
- oracle-best test(최대 test step)도 final과 큰 차이가 없었다 — 적어도 이
  snapshot 범위에서는 “더 이른 checkpoint를 골라 큰 이득”이 없었다.

## 3. 해석

- validation 기능(테스트 누수 없음)은 구현됐고 val-test 상관도 높았다.
  그러나 2함수·588예시 validation은 선택에 충분하지 않았다. 특히 seed2처럼
  낮은 val 정확도(20%)에서 max를 고르면 우연 변동이 선택을 지배한다.
- train 함수를 8개로 줄이는 비용(10→8)도 컸다. E27의 평균63.1%와 직접
  비교할 수 없고, 같은 train8에서도 early stopping은 final을 못 이겼다.
- “validation이 있으면 불안정성 해결”이라는 낙관은 아직 근거 부족.
  더 큰 validation(예: 같은 train 함수의 held-out 에피소드, cross-validation,
  여러 split)과 selection rule이 필요하다.
- test를 사용해 oracle-best step을 고르는 것은 leakage이고, 그 oracle조차
  33.9%로 큰 상승이 없었다.

## 4. 한계

- validation 함수2개·한 split·3 seeds만. val이 너무 작고 함수 구성이 대표성
  제한적.
- train8로 축소된 절대치는 E27과 비교 불가. train10를 유지하는 validation
  방법(에피소드 분할)은 미시험.
- snapshot 간격 250 steps, 2,500 steps까지. 더 긴 학습·더 촘촘한 checkpoint
  미시험.
- dropout·regularization·앙상블과의 결합 없음.
- D₇만. affine 전체·non-permutation에 대한 validation 연구는 미시험.
- E36 전용 단위 테스트는 없어 전체 108 passed 그대로.

## 5. 다음 라운드

1. **episode-level validation**으로 train 함수를 잃지 않고 step 선택.
2. **다중 split · cross-validation**으로 val-test 관계 재검증.
3. n5/n6 seed 앙상블·confidence 보정, D₇ disagreement gate.
4. 한국어 자유 표현 변형.

## 6. 재현 명령

```powershell
cd C:\looped
.venv-rocm\Scripts\python.exe -m hangul_core.e36_validation_early_stop_eval
.venv-rocm\Scripts\python.exe -m pytest -q
```

## 7. 산출물

| 내용 | 경로 |
|---|---|
| E36 early-stopping 평가 | `src/hangul_core/e36_validation_early_stop_eval.py` |
| E36 snapshot·요약 | `results/hangul_core/e36_validation_early_stopping/summary.json` |
| E27 원 split 기준선 | `results/hangul_core/e27_dihedral_induction/summary.json` |
| E30 신뢰성 감사 | `docs/HANGUL_CORE_E30_REPORT.md` |
| 전체 테스트 | 108 passed |

