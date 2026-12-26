# 선택 3단계: RLT-lite + weight-tied shallow decoder loop

작성일: 2026-12-26 (KST)  
전제: 1·2단계 완료 후 실행한 **선택적 후속 ablation**. RLT-lite의 토큰 간
재귀는 유지하고, 각 토큰 상태를 갱신할 때 같은 decoder block을 2회 또는
4회 반복한다.

## 0. 결론

같은 파라미터(128,950개)로 depth 1→2→4를 비교했다. **depth 4는 ID 자유생성
완전정답을 77.8%→86.5%로 올렸지만, depth 2는 68.4%로 떨어져 단조적 이득이
아니었고 OOD 완전정답은 세 depth 모두 0.0%였다.** depth 4는 학습 시간이
2.25배로 늘고 고정 OOD 추적에서 마지막 상태 L2 노름 평균이 2.30→5.89,
상태 코사인 평균이 −0.001→−0.102로 악화됐다. 따라서 **OOD 난제에 대한
이득이 없고 안정성 비용이 있어 코어 후보에서 채택하지 않는다.** 기본 코어는
`decoder_loops=1`(원래 RLT-lite)을 유지한다.

## 1. 무엇을 반복했나

`RLTLite(decoder_loops=d)`에서 각 토큰 t의 상태 갱신은 다음과 같다.

```text
x_0 = u_t = e_t + 0.1 * g_t * W_s RMSNorm(s_{t-1})   # 기존 gated merge
for j = 1..d:
    a_j = x_{j-1} + CrossAttn_j(RMSNorm(x_{j-1}), e[1:t+1])
    x_j = a_j + FFN(RMSNorm(a_j))
s_t = x_d
```

`CrossAttn_j`와 `FFN`은 모든 j에서 **같은 가중치**를 재사용한다. 따라서
파라미터 수는 d=1·2·4 모두 정확히 같고(RMSNorm 포함), 추가 depth는 토큰당
연산량만 늘린다. `d=1`은 기존 경로와 수학적으로 동일하다. d=2는 +1회,
d=4는 +3회의 추가 decoder pass다.

## 2. 프로토콜

- 과제·데이터·토크나이저: 2단계 `color_rewrite`, 축약 한국어 프롬프트,
  ByteLevel BPE vocab 310, train 351/ID 351/OOD 192, max_pos 160.
- 모델: `d_model=64, n_heads=4, d_ff=128, init_scale=0.5`, RLT-lite.
- 최적화: AdamW lr 1e-3, wd .01, warmup 5%+cosine, 1500 steps, batch 64,
  grad clip 1.0. seeds 0·1·2.
- **동일 조건**: 파라미터 수·데이터·스텝·배치·디코딩·평가 프로토콜이 같다.
  **compute-matched는 아니다**: depth 2/4는 토큰당 decoder pass가 늘어 더
  비싸다. depth 1 결과는 2단계의 `rlt_init05_seed{0,1,2}.json`을 그대로
  재사용했고, depth 2/4만 새로 학습했다.
- 평가는 2단계와 동일: ID 길이 1..8, OOD 9·10·12·16, 자유생성은 길이별
  12 예시(greedy, seed당 ID 96·OOD 48), `verify_completion`으로 생각 전체와
  답을 엄격 채점.
- 안정성 프로브(사후 추가): 각 체크포인트를 strict load하고 고정 ID 길이 8과
  OOD 길이 16의 앞 8 예시를 **전체 프롬프트+gold 완성**으로 한 번에 넣어
  마지막 토큰까지의 상태 L2·코사인·attention을 기록했다. 이는
  `summarize_trace`의 기존 진단이며, 야코비안을 직접 계산한 것은 아니다.

## 3. 결과 (3 seeds 평균 ± 표본SD)

| depth | 파라미터 | ID TF 토큰 | ID TF 생각일치 | ID 자유 답 | **ID 자유 완전** | OOD TF 토큰 | OOD TF 답 | OOD 자유 형식 | OOD 자유 답 | **OOD 자유 완전** | train 시간 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **1** | 128,950 | 98.43 ± 1.04 | 76.54 ± 12.68 | 81.60 ± 10.84 | 77.78 ± 13.83 | 64.68 ± 1.25 | 0.0 | 20.83 | 7.64 ± 4.34 | **0.0** | 387.9 ± 26.1 s |
| 2 | 128,950 | 97.24 ± 2.81 | 64.20 ± 21.75 | 73.61 ± 15.18 | 68.40 ± 21.51 | 65.08 ± 3.65 | 1.74 ± 3.01 | 13.19 ± 16.18 | 4.17 ± 7.22 | **0.0** | 577.4 ± 2.3 s |
| 4 | 128,950 | 98.99 ± 0.78 | 81.77 ± 10.08 | 88.19 ± 6.94 | **86.46 ± 9.94** | 64.15 ± 1.96 | 0.0 | 23.61 ± 20.45 | 6.94 ± 6.01 | **0.0** | 873.2 ± 7.4 s |

OOD 자유생성 완전정답은 세 depth 모두 0%였다. depth 2의 `OOD TF 답`
1.74%는 seed 0 한 개에서 나온 5.21%(10/192)뿐이고, 자유생성 완전정답은
0%다. depth 4의 OOD TF 답 정확도는 0%, OOD 자유생성 형식률은
23.6±20.5%로 seed 간 분산이 매우 컸다.

### 3.1 길이별 ID 자유생성 완전정답

| 길이 | depth 1 | depth 2 | depth 4 |
|---:|---:|---:|---:|
| 1 | 100% | 100% | 100% |
| 2 | 100% | 100% | 100% |
| 3 | 97.2% | 91.7% | 100% |
| 4 | 91.7% | 72.2% | 91.7% |
| 5 | 94.4% | 77.8% | 97.2% |
| 6 | 47.2% | 41.7% | 61.1% |
| 7 | 52.8% | 38.9% | 69.4% |
| 8 | 38.9% | 25.0% | **72.2%** |

depth 4의 ID 이득은 주로 길이 6–8에서 나왔다. 그러나 depth 2가 대부분
길이에서 depth 1보다 낮아 **depth에 따른 단조 증가가 아니다**. depth 4의
seed별 ID 자유생성 완전정답은 91.7%, 92.7%, 75.0%로 seed 2만 상대적으로
낮다. 3 seeds·단일 과제 결과를 일반적인 "depth가 깊을수록 낫다"로 해석하면
안 된다.

### 3.2 상태 노름·방향 안정성 (OOD 길이 16, 고정 8 예시, 3-seed 평균)

| depth | 마지막 상태 L2 평균 | 마지막/첫 상태 L2 비 | 상태 코사인 평균 | 정규화 attn 엔트로피 | 유한값 |
|---:|---:|---:|---:|---:|---|
| 1 | 2.30 | 1.32 | −0.001 | 0.993 | 전부 예 |
| 2 | 3.72 | 1.38 | −0.064 | 0.986 | 전부 예 |
| 4 | 5.89 | 1.36 | −0.102 | 0.999 | 전부 예 |

깊이가 늘면 NaN/Inf 없이 유한하기는 하지만, **상태 L2 노름이 커지고
연속 상태의 코사인이 음수 쪽으로 이동**한다. depth 4는 attention 엔트로피도
거의 최대(0.999)로 집중에 도움이 되지 않았다. 노름 자체가 곧 실패는 아니며
야코비안 안정성을 직접 보장하지 않지만, OOD 이득이 없는 상태에서 관측된
비용·불안정 신호다.

## 4. 판정과 다음 액션

- **채택하지 않음.** `decoder_loops=1`을 RLT-lite 코어로 유지한다. depth 2/4는
  코드의 선택적 ablation 플래그로만 남기며 기본 모델·한국어 기준선의 설정을
  바꾸지 않는다.
- depth 4의 ID 완전정답 +8.7%p는 작은 파일럿에서 관측된 exploratory 신호다.
  OOD 일반화에는 0%p 이득이고, depth 2는 오히려 −9.4%p이며, depth 4는 학습
  시간이 2.25배다. "어려운 추론 토큰에서의 깊이 이득"은 이번 결과로
  지지되지 않는다.
- 다음에는 (a) depth별 seed를 늘려 ID 이득의 재현성을 확인하고, (b) depth를
  adaptive하게 쓰는 가치-계산 제어를 검토할 수 있다. 다만 그 전에 노름
  드리프트를 직접 다루는 정규화·잔차 스케일이 필요하다. 이번 결과만으로
  depth-loop를 핵심으로 승격하거나 추가 대규모 실험을 정당화하면 안 된다.

## 5. 한계

- 3 seeds·단일 `color_rewrite` 과제, 1500 steps, 8 예시의 안정성 프로브다.
  OOD 완전정답 0%는 어려운 과제라서 바닥 효과가 있고, ID 이득은 seed 간
  분산이 크다.
- 파라미터·스텝은 같지만 **compute는 같지 않다**. depth 4는 같은 토큰을
  처리하는 데 decoder pass가 4배이며, 벽시계는 약 2.25배였다.
- decoder block 전체를 weight-tied로 반복하는 한 가지 형태만 시험했다.
  encoder depth loop, residual scale 변경, Jacobian spectral norm 직접
  측정은 하지 않았다. attention 진단은 마지막 pass의 것을 기록한다.
- OOD 교사강제 수치의 미세한 차이(±1%p)는 192 예시·3 seeds에서 노이즈
  범위이며, 완전정답 0%를 뒤집지 못한다.

## 6. 재현 명령과 산출물

```powershell
cd C:\looped

# depth 2 (depth 4는 --decoder-loops 4, 파일명 rlt_d4로 교체), seed 0
.venv-rocm\Scripts\python.exe -m ecore_lite.train_ko_pilot `
  --arch rlt --benchmark color_rewrite --tokenizer bpe --prompt-style compact `
  --bpe-vocab-size 500 --d-model 64 --n-heads 4 --d-ff 128 --max-pos 160 `
  --steps 1500 --batch-size 64 --lr 1e-3 --weight-decay 0.01 `
  --warmup-frac 0.05 --eval-every 500 --log-every 100 --seed 0 --device cuda `
  --init-scale 0.5 --decoder-loops 2 `
  --out results\rlt_depth_loop_pilot\color_bpe\rlt_d2_seed0.json `
  --save-model results\rlt_depth_loop_pilot\color_bpe\rlt_d2_seed0.pt

# depth1(기존 2단계 run)과 depth2/4 집계 + 안정성 프로브
.venv-rocm\Scripts\python.exe -m ecore_lite.analyze_ko_depth_loop --stability
.venv-rocm\Scripts\python.exe -m pytest -q
```

| 산출물 | 경로 |
|---|---|
| depth 2·4 원자료 | `results/rlt_depth_loop_pilot/color_bpe/rlt_d{2,4}_seed{0,1,2}.json` |
| 체크포인트 | `results/rlt_depth_loop_pilot/color_bpe/rlt_d{2,4}_seed{0,1,2}.pt` |
| 집계·안정성 추적 | `results/rlt_depth_loop_pilot/summary.json` |
| 코드 | `src/ecore_lite/models.py`의 `decoder_loops`, `analyze_ko_depth_loop.py` |
| 원래 depth 1 기준선 | `results/rlt_ko_pilot/color_bpe/rlt_init05_seed{0,1,2}.json` |
| 2단계 주 보고서 | `docs/KO_PILOT_REPORT.md` |

