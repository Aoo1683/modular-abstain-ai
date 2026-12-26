# ROCm GPU 후속 실험: 폭 128에서 RLT-lite의 seed 의존적 길이 일반화

작성일: 2026-12-26 (KST)

## 한 줄 요약

RX 9070 ROCm GPU로 폭을 64 → 128로 키워 다시 실험했더니, **RLT-lite 10 seeds 중 3 seeds가 학습 길이 8의 2배(16)를 넘어 최대 7.5배(60)까지 일반화하는 알고리즘을 찾았다.** 다만 나머지 7 seeds는 OOD 평균 39.0~62.0%로, 성공은 seed 의존적이며 분포가 이봉형(bimodal)이다. FFN은 10 seeds 모두 OOD 평균 44.1~50.2%에 머물렀다.

이 결과는 "토큰 간 순환이 길이 일반화에 유리할 수 있다"는 가설을 강화하지만, **E-CoRe 전체 통합이나 프론티어 모델 성능에 대한 증거는 아니다.**

## 1. GPU 환경 확인

작업공간의 기존 Python 3.12 환경에 ROCm PyTorch가 이미 설치되어 있었다. 별도 `.venv-rocm`(시스템 site-packages 상속)을 만들어 프로젝트만 추가 설치했고, 전역 Python 환경의 torch는 건드리지 않았다.

| 항목 | 값 |
|---|---|
| 장치 | AMD Radeon RX 9070 (`gfx1201`), 16,304 MB VRAM, 28 CU |
| PyTorch | `2.9.1+rocm7.2.1`, Python 3.12 |
| HIP | `7.2.53211-158bd99533` |
| Windows에서의 API | ROCm PyTorch도 `torch.cuda` API를 사용 (`torch.cuda.is_available() == True`) |
| 검증 | 4096×4096 fp16 matmul, autograd backward, 모델 학습 모두 정상 |
| 1차 CPU 파일럿 | 별도 Python 3.10 + `torch 2.14.1+cpu` |

GPU는 `d=256` FFN 기준 batch 256에서 대략 28ms/step으로 측정됐다. 같은 조건의 ROCm wheel CPU fallback은 수 초/step이어서, 폭 128 이상의 다중 seed 실험을 현실적인 시간에 할 수 있었다. (서로 다른 PyTorch 버전 간 wall-clock 비교이므로 속도 향상 수치로 인용하지 않는다.)

## 2. 프로토콜

- 과제: 1차와 동일한 \(S_5\) 인접 교환 4개 합성, 5-class 최종 심볼 예측.
- 학습 길이 1~8 균등 샘플, 평가 길이 1,2,4,6,8,9,10,12,16 (길이별 512 예시, 고정 시드). OOD 평균은 9·10·12·16의 평균. 우연 수준 20%.
- `d_model=128`, heads 4, `d_ff=256`, loops 8, batch 128, 2500 AdamW step, lr \(10^{-3}\), warmup+cosine, weight decay 0.01.
- `ffn`(서로 다른 8층)과 `rlt`(축소 RLT-lite)는 seeds 0~9, `looped` dense와 `looped_moe`는 seeds 0~2 (비용 때문에 3 seeds만).
- 모든 실험은 `--device cuda`로 GPU에서 동일한 코드 경로를 사용했다.
- RLT-lite는 1층 causal encoder + 토큰마다 반복되는 1층 cross-attention decoder이며, 이전 토큰의 최종 상태를 gated merge로 전달한다. **공식 RLT 구현이 아닌 초소형 독자 근사**다.

## 3. 결과

### 3.1 폭 64(1차 CPU) vs 폭 128(GPU)

| d_model | 모델 | n seeds | 파라미터 | ID 평균 | OOD 평균 ± 표본SD |
|---:|---|---:|---:|---:|---:|
| 64 | FFN (depth 8) | 3 | 269,893 | 99.4% | 41.8 ± 2.9% |
| 64 | Looped dense | 3 | 38,789 | 99.1% | 36.3 ± 4.1% |
| 64 | Looped top-1 MoE | 3 | 88,773 | 96.8% | 41.6 ± 0.3% |
| 64 | RLT-lite | 3 | 83,845 | 100.0% | 52.5 ± 3.9% |
| **128** | **FFN (depth 8)** | **10** | **1,064,069** | **99.7%** | **47.2 ± 2.2%** |
| 128 | Looped dense | 3 | 143,109 | 99.9% | 41.9 ± 1.9% |
| 128 | Looped top-1 MoE | 3 | 341,381 | 99.7% | 46.7 ± 2.2% |
| **128** | **RLT-lite** | **10** | **323,333** | **100.0%** | **64.6 ± 25.4%** |

![Width scaling and seed distribution](../results/figures/width_scaling.png)

### 3.2 폭 128 RLT-lite: 평균 하나로 요약할 수 없는 분포

RLT-lite 10 seeds의 OOD 평균(길이 9·10·12·16 평균):

`43.8, 56.8, 99.9, 62.0, 61.5, 39.0, 43.6, 41.0, 98.7, 100.0` (%)

- 평균 64.6%, 표본SD 25.4%, 중앙값 59.2%, 범위 39.0~100%.
- **3/10 seeds가 OOD 평균 > 90%** (seed 2, 8, 9). 나머지 7 seeds의 평균은 약 49.7%로 FFN 평균(47.2%)과 비슷하다.
- FFN 10 seeds는 OOD 평균 최소 44.1%, 최대 50.2%로 전부 비슷했다.
- 따라서 "RLT-lite 평균이 FFN보다 높다"는 서술만으로는 부족하다. **실제 분포는 성공 모드와 부분 일반화 모드의 이봉형이며, 성공 확률은 이 설정에서 관측상 3/10이다.** n=10의 추정이므로 성공률 추정의 불확실성은 크다.

### 3.3 성공한 seed는 길이 60까지 일반화한다

폭 128 RLT-lite seed 2를 같은 설정으로 다시 학습해(테스트 길이만 확장) 평가했다. GPU 비결정성 때문에 원래 실행(길이 16에서 99.8~100%)과 재학습(99.0%)이 소수점에서 달라졌지만 둘 다 성공 모드였다.

| 평가 길이 L | 16 | 20 | 24 | 32 | 48 | 60 |
|---:|---:|---:|---:|---:|---:|---:|
| 재학습 run, held-out 512/길이 | 99.0% | 98.4% | 99.4% | 98.4% | 95.9% | 94.7% |
| 새 평가 seed로 2048/길이 재평가 | 99.0% | — | 98.4% | 97.9% | 96.6% | 95.6% |

학습 최대 길이는 8이므로, 이 seed는 **학습 길이의 7.5배인 60**에서도 95% 내외를 유지했다. 위치 임베딩은 최대 64까지 있고 10 이상의 위치는 학습에 쓰이지 않았으므로, 단순히 "본 길이를 외운" 결과로 보이지 않는다. 다만 길이가 길어질수록 완만히 하락하므로 완벽한 불변 알고리즘은 아니다.

![RLT-lite successful seed length extrapolation](../results/figures/rlt_extended_lengths.png)

재현 파일: `results/permutation_gpu/w128_ext/rlt_seed2.json`, `rlt_seed2_fresh_eval.json`, `results/permutation_gpu/checkpoints/rlt_w128_seed2.pt`.

### 3.4 폭 256은 이 예산에서 해석 불가

폭 256에서 `d_ff=512`, batch 128, 2500 step, seed 0으로 FFN과 RLT-lite를 한 번씩만 돌렸다. 둘 다 학습 자체가 덜 수렴했다.

- FFN: ID 평균 95.0%, OOD 평균 43.0%.
- RLT-lite: ID 평균 93.4%, OOD 평균 44.7%.

같은 토큰 예산에서 더 큰 모델은 최적화가 덜 됐을 수 있다. 이 데이터는 **폭 스케일링 결론에 사용하지 않는다.** 결과는 `results/permutation_gpu/w256_undertrained/`에 “exploratory only” 표시와 함께 보존했다. 제대로 된 스케일링 곡선에는 learning rate/batch/warmup을 폭에 맞춰 조정하고 더 긴 학습이 필요하다.

## 4. 해석

1. **가능성이 더 분명해졌다.** 폭 64에서는 RLT-lite가 조금 앞섰지만 아무도 OOD를 완전히 풀지 못했다. 폭 128에서는 10 seeds 중 3 seeds가 길이 16을 거의 완벽히 풀고, 그중 하나는 길이 60까지 일반화했다. "토큰 간 상태 운반이 길이 일반화 알고리즘을 학습할 수 있다"는 존재 증명으로는 유의미하다.
2. **하지만 신뢰할 수 있는 해법은 아니다.** 같은 아키텍처·같은 예산에서도 7/10 seeds는 FFN과 비슷하거나 낮은 OOD에 머문다. 분산이 너무 커서 단일 학습의 성공을 재현 가능한 능력으로 오인하면 안 된다. 성공/실패 basin을 예측하거나 안정화하는 방법(초기화, 스케줄, Jacobian/노름 진단, 조기 신호)이 다음 연구 질문이다.
3. **가상 깊이 루프(looped dense, looped MoE)는 여전히 이득이 없다.** 폭 128에서도 평균 OOD가 41.9%, 46.7%로 FFN 47.2%를 넘지 못했다(단 n=3). RLT-lite의 성공은 "가중치를 여러 번 재사용하는 루프" 일반이 아니라 **토큰을 순차적으로 읽으며 상태를 운반하는 inductive bias**와 연결되어 보인다.
4. **4계층 E-CoRe 통합은 여전히 미검증이다.** 이 실험은 식 1의 루프/순환 부분만 다뤘다. 학습된 에너지 탐색, CMS 게이트, 자기개선, 협업은 바뀌지 않았다.

## 5. 재현

```powershell
cd C:\looped
.venv-rocm\Scripts\python.exe -m pytest -q

# 예: 폭 128 RLT-lite seed 0
.venv-rocm\Scripts\python.exe -m ecore_lite.train_permutation `
  --kind rlt --steps 2500 --batch-size 128 --d-model 128 --d-ff 256 `
  --loops 8 --seed 0 --device cuda `
  --out results\permutation_gpu\w128\rlt_seed0.json

# 폭 128 전체 FFN 0..9, RLT 0..9, looped 0..2, looped_moe 0..2를 채운 뒤:
.venv-rocm\Scripts\python.exe -m ecore_lite.analyze_scaling

# 성공 seed 2의 확장 길이 재학습 + 체크포인트 저장
.venv-rocm\Scripts\python.exe -m ecore_lite.train_permutation `
  --kind rlt --steps 2500 --batch-size 128 --d-model 128 --d-ff 256 `
  --loops 8 --seed 2 --device cuda `
  --test-lengths 1 2 4 6 8 9 10 12 16 20 24 32 48 60 `
  --save-model results\permutation_gpu\checkpoints\rlt_w128_seed2.pt `
  --out results\permutation_gpu\w128_ext\rlt_seed2.json

# 저장한 체크포인트를 새 테스트 seed·2048 예시/길이로 재평가
.venv-rocm\Scripts\python.exe -m ecore_lite.eval_checkpoint `
  --checkpoint results\permutation_gpu\checkpoints\rlt_w128_seed2.pt `
  --lengths 16 24 32 48 60 --examples-per-length 2048 `
  --batch-size 256 --seed 987654 --device cuda `
  --output results\permutation_gpu\w128_ext\rlt_seed2_fresh_eval.json
```

`.venv-rocm`은 `py -3.12 -m venv --system-site-packages .venv-rocm` 후 `pip install -e . --no-deps pytest matplotlib`로 만들었다. 기존 CPU 재현 스크립트 `scripts\reproduce_all.ps1`은 그대로 유효하다.
