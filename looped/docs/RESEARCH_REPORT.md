# E-CoRe 통합 청사진: 비판적 감사와 CPU·ROCm 마이크로 파일럿

작성일: 2026-12-25 (KST)  
작업공간: `C:\looped`  
상태: 탐색적 마이크로 파일럿(1차 CPU + ROCm GPU 폭 128 후속). 프론티어 모델 성능 비교가 아님.

## 0. 한 페이지 요약

**질문: 이 청사진의 요소들을 합쳐 기존 성능을 뛰어넘는 AI 모델을 만들 수 있겠는가?**

**답: 청사진은 좋은 연구 프로그램이지만, 지금 근거로 "기존 SOTA를 이긴다"고 말할 수는 없다.** 네 요소를 단순히 합친다고 초지능이 생긴다는 이론적 근거는 없고, 각 요소의 논문은 대부분 개별 벤치마크에서 자기 컴포넌트만 검증했다. 이번 작업은 그 간극을 메우기 위한 **반증 우선(falsification-first) 파일럿**이다.

이번에 실제로 만든 것:

1. **문헌·수치 감사**: 2025~2026년 핵심 논문의 주장·수치·수식이 제안서와 맞는지 원문 기준으로 점검했다. Parcae의 "6.3% 혼잡도"는 **검증 퍼플렉시티 6.3% 감소**의 오기이며, EBR·Titans·CMS·DGM의 메커니즘도 제안서에서 상당히 단순화되어 있었다. → [LIT_AUDIT.md](LIT_AUDIT.md)
2. **수식 반례**: "주입 행렬의 스펙트럼 노름 < 1이면 루프가 안정"이라는 조건이 성립하지 않는 2×2 반례를 만들었다. 주입 노름이 0.5여도 루프 Jacobian의 스펙트럼 반지름은 1.5가 될 수 있다. → `src/ecore_lite/spectral_audit.py`, `results/spectral_audit.json`
3. **파일럿 1 — 루프 vs 토큰 순환**: 1차 CPU(d_model=64, 3 seeds)에서 학습 길이 ≤8은 모두 96.8~100%였고, 길이 9~16 OOD 평균은 RLT-lite **52.5±3.9%**, FFN **41.8±2.9%**, 루프 dense **36.3%**, 루프 MoE **41.6%**였다. 이후 RX 9070 ROCm GPU로 **폭 128**을 확장하자 RLT-lite 10 seeds 중 **3 seeds가 OOD 평균 >90%**에 도달했고, 그중 한 seed는 학습 길이 8의 7.5배인 **길이 60에서도 94.7~95.6%**를 유지했다. 다만 10-seed 평균은 64.6±25.4%로 분포가 이봉형이고 성공이 seed 의존적이다. FFN 10 seeds는 47.2±2.2%에 머물렀다. → 4·4b절, [그림](../results/figures/permutation_ood.png), [GPU 후속](GPU_FOLLOWUP.md)
4. **파일럿 2 — 검증 게이트 메모리 독성**: 선형 연상 기억에서 놀라움 기반 쓰기는 공격 성공률 47.5%였다. verifier 탐지율을 1.0→0.95→0.8→0.5로 낮추면 공격 성공률이 0→1.9→8.7→31.2%로 다시 올라갔다. 게이트는 **verifier가 맞을 때만** 작동한다. → 아래 5절, [그림](../results/figures/memory_poison.png)
5. **방향 브레인스토밍 14개**, 그중 P0 우선순위는 (D1) 루프 전체의 축약성, (D3) 놀라움과 신뢰의 분리 메모리, (D4) 가치 기반 정지·탐색 제어기, (D6–D7) 격리된 자기개선·레드팀, (D2) 공정한 스케일링 실험이다. → [BRAINSTORM.md](BRAINSTORM.md)

**가능성이 보이는 곳**: 토큰 간 순환(RLT류)이 길이 외삽에 도움이 된다는 약한 신호, 그리고 검증·출처가 붙은 기억 쓰기 정책. **아직 검증되지 않은 곳**: 학습된 에너지 기반 탐색, 3단 CMS의 실제 이득, 자기개선 외곽 루프, 다중 에이전트 잠재 협업. **당장 고쳐야 할 곳**: 수식 1의 불충분한 안정성 조건, 수식 4의 미정의 검증·이중 적분 안정성, 수식 5의 평가 격리 부재.

> 이 보고서의 실험은 전부 작은 합성 과제에서 했다. 1차는 6코어 CPU, `d_model=64`, 2500 optimizer step, 3 seeds였고 메모리 시뮬레이션은 5 seeds다. 후속은 Radeon RX 9070 ROCm GPU, `d_model=128`, 2500 step, FFN·RLT-lite 10 seeds(루프 dense·MoE 3 seeds)다. 수치는 이 장난감 설정의 것이며 LLM 능력이나 프론티어 성능에 대한 증거가 아니다. **부정적 결과는 "E-CoRe가 불가능"이 아니라 "이 규모·이 구현에서는 주장이 성립하지 않았다"** 로 읽어야 한다.

---

## 1. 왜 "합치면 이긴다"가 아직 성립하지 않는가

제안서는 각 계층을 "검증된 연구 요소"라고 부르지만, 실제로 검증된 것은 각 요소의 **개별 설정·벤치마크에서의 저자 보고**다. 통합 아키텍처 \(E_{\rm CoRe}\)에 대해서는 다음이 모두 미정이다.

- 루프 코어의 정확한 상태/파라미터 공유 방식, 토큰 간 상태 \(\bar H\)와 루프 깊이 \(r\)의 인터페이스.
- 에너지 \(E_\phi\)를 무엇으로 학습하고, 어떤 데이터로 보정하며, 정지·선택·다음 상태 제안 중 무엇을 맡기는지.
- 검증 신뢰도 \(\omega_{\rm ver}\)의 정의, 비용, 오류 상관, 공격 표면.
- 자기개선 대상 \(\mathcal A\)의 권한 경계, 평가기 격리, held-out 테스트 생성 방식, \(R_{\rm exec}\)의 신뢰성.
- 모든 구성요소의 **동일 compute·파라미터·데이터·시드** 비교 프로토콜.

이 상태에서 "네 요소를 다 합치면 더 크다"는 주장은 **상호작용에 대한 가설**이지 결론이 아니다. 더구나 각 요소는 서로 비용을 만든다. 루프는 순차 계산으로 GPU 활용도를 떨어뜨리고, K개 탐색은 계산을 K배로 늘리며, 검증 게이트와 자기개선은 평가 인프라와 공격면을 키운다. 통합이 "곱셈적 이득"을 내려면 각 요소의 이득이 상쇄 비용을 넘어야 하는데, 그 증거는 아직 없다.

### 2025~2026 문헌에서 확인한 긍정적 신호

반대로 전부 부정적인 것도 아니다.

- [Parcae](https://arxiv.org/abs/2604.12946)는 루프의 안정성을 주입 행렬의 대각 파라미터화로 다스려 1.3B 파라미터에서 matched Transformer 대비 CORE +2.99점, 2배 큰 Transformer의 87.5% 상대 품질을 보고했다. 단 이는 "루프가 마법"이라는 뜻이 아니라 **안정화된 루프가 스케일링에서 경쟁력이 있다**는 저자 보고다.
- [RLT](https://arxiv.org/abs/2610.07591)는 8층 모델에서 토큰 간 상태 피드백이 패리티·S5 길이 외삽을 크게 개선한다고 보고했다. 단 세부 설정(고정 길이 32에서 학습, 8층, width 512)의 결과이며, 우리의 축소 구현은 그 수치를 재현하지 못했다.
- [Ouro](https://arxiv.org/abs/2510.25741), [Loopie](https://arxiv.org/abs/2607.16051), [Looped-MoE 연구](https://arxiv.org/abs/2605.09165)는 루프/루프-MoE가 특정 스케일에서 매칭 기준선보다 낫다는 자기 보고를 제공한다.
- [Titans](https://arxiv.org/abs/2501.00663)와 [TNT](https://iclr.cc/virtual/2026/poster/10007137), [MesaNet](https://proceedings.iclr.cc/paper_files/paper/2026/hash/2c3d5a4eff20d24390a445762d61bfbb-Abstract-Conference.html)은 테스트 시 메모리의 효율·품질을 개별적으로 개선했다.

따라서 방향 자체를 버릴 이유는 없다. 다만 **"검증된 요소의 합"이라는 프레이밍을 "검증되지 않은 상호작용 가설"로 바꾸고, 각 가설을 절연해 시험해야 한다.**

---

## 2. 수식 감사: 무엇이 검증되었고 무엇이 새로운가

제안서의 수식 1~5는 모두 "기존 수식"과 "제안 수식"이 섞여 있다. 에너지 기반 병렬 탐색(2·3)과 검증 게이트 CMS(4)는 아이디어로서는 새롭지만, 원 논문의 정리나 구현을 그대로 재진술한 것이 아니다. 아래는 기술적 감사 결과다.

### 식 1 — 스펙트럼 안정화 루프-MoE

제안한 \(\sigma_{\max}(W_{\rm inj})\le \rho<1\)은 **충분조건이 아니다.** 일반적인 필요조건도 아니다. 한 루프 스텝을

\[
T_r(h)=(1-g_r(h))\odot h+g_r(h)\odot F_r(\mathrm{RMSNorm}(h),M,\bar H)
\]

라고 쓰면, \(\partial T_r/\partial h\)에는 잔차 경로 \((1-g)I\), 게이트의 상태 의존성, 어텐션·FFN·라우터 가중치, RMSNorm의 접선 야코비안이 모두 들어간다. 한 인수의 노름을 1 미만으로 잡아도 곱의 스펙트럼 반지름은 1을 넘을 수 있다.

`spectral_audit.py`의 반례: \(g=0.5\), \(A=\mathrm{diag}(2,0.2)\), \(B=0.5I\), \(u=0.5e_1\), \(T(h)=0.5h+0.5(Ah+Bu)\). 주입 \(B\)의 스펙트럼 노름은 0.5(<1)이지만 루프 Jacobian의 고유값은 1.5, 0.6이고, 유계 입력에도 상태 노름이 0.125→…→831로 발산한다. RMSNorm을 포함한 2번째 예에서는 점 (1,0)에서 접선 야코비안 노름이 7.57이었다.

**수정 방향**: 고정 문맥에서 루프 사상 전체가 축약 \(\|T(h)-T(h')\|\le q\|h-h'\|\), \(q<1\)이라는 조건을 세우거나, 실제 야코비안 \(J_r=\partial T_r/\partial h\)의 스펙트럼 노름이 학습 경로에서 1 미만이 되도록 정규화한다. [Parcae](https://arxiv.org/abs/2604.12946) 역시 비선형 잔차 블록의 Lipschitz 상수 \(L_R\)에 대한 조건부 정리를 두고 있으며, 주입 파라미터만의 조건이 아니다. 우리는 이 제안을 새 가설로 기록하고, 학습 중 실제 야코비안 노름 진단을 다음 실험으로 남겼다.

### 식 2·3 — 에너지 기울기 탐색과 합리적 정지

EBR은 에너지 \(E_\theta(z;x)\)를 학습해 **추론 시 기울기로 상태를 갱신하고 접선 그래디언트 노름으로 정지**할 수 있음을 보였다. 그러나 제안서의 일반 랑주뱅 식과 기대 에너지 감소·비용 비교 정지는 EBR의 식이 아니다. EBR은 RMS 정규화·구면 사영·온도 노이즈·세그먼트 상한을 쓰며, "작은 그래디언트가 정답을 보증하지 않는다"고 명시한다.

또한 \(E_\phi(z;c,\mathcal V_{\rm ext})\)가 낮을수록 "논리적으로 일관"된다는 보장은 학습 목적함수가 만드는 것이지, 에너지라는 이름에서 따라오는 성질이 아니다. OOD에서 에너지는 과신할 수 있고, 기울기 강하는 데이터 다양체 밖에서 무의미할 수 있으며, \(\gamma C\)의 단위는 에너지와 맞지 않을 수 있다.

**수정 방향**:

- **방향 제안**과 **정지 판단**을 분리한다. 정지는 별도의 가치 함수 \(V_\psi(z_r,b)\) — 지금 멈출 때의 성공 확률 vs \(b\)스텝 더 쓸 때의 성공 확률 — 로 결정한다. 비용에는 도구 호출·메모리 쓰기·verifier 호출까지 넣는다.
- 정지 기준은 점추정이 아니라 **보정된 신뢰 하한**으로 둔다. 예: "한 스텝 더 쓸 때의 성공 확률 이득의 신뢰 하한 > 비용"일 때만 계속한다.
- 최종 선택은 에너지 최솟값만으로 하지 않고, 학습된 Q-head 또는 독립 verifier 점수와 결합한다. 모든 후보가 나쁘면 답하지 않고 보류(abstain)하는 선택지가 필요하다.
- \(\lambda_{\rm div}\max_j\mathrm{Sim}(z_k,z_j)\) 같은 잠재 코사인 페널티는 "다양성"의 대리일 뿐이다. 의미 있는 다양성은 서로 다른 유효 해·증명 경로의 수로 측정해야 한다. 독립 랑주뱅 K개보다 SMC/입자 필터·온도 어닐링·저불일치 샘플링이 더 나을 수 있다는 것은 **미검증 가설**이다.

### 식 4 — 검증 게이트 다중 주파수 연속 메모리

세 가지 문제가 있다.

1. **Titans/Nested Learning과 다른 혼합이다.** Titans의 업데이트는 단순 \((Mk-v)k^\top\)가 아니라 데이터 의존 모멘텀 \(S_t=\eta_tS_{t-1}-\theta_t\nabla\ell(M_{t-1};x_t)\), 망각 \(M_t=(1-\alpha_t)M_{t-1}+S_t\)를 쓴다. Nested Learning의 CMS는 MLP 블록/옵티마이저 파라미터를 주파수별 청크 경계에서 갱신하는 구조로, "메모리 슬롯별 \(\tau_j\) 시계"가 아니다. 제안서 식은 따라서 기존 검증식이 아니라 **새로운 이중 적분 메모리**다.
2. **스케일·안정성 영역이 지정되지 않았다.** \(U_t^{(j)}=\mu_jU_{t-1}^{(j)}-\eta_j\omega_t\mathbb I[\dots]S_t^{(j)}\), \(M_t^{(j)}=(1-\beta_t^{(j)})M_{t-1}^{(j)}+U_t^{(j)}\)에서 \(U\)는 감쇠하며 \(M\)에 매 스텝 더해진다. \(\eta,\beta,\mu,\tau\)의 스케일을 맞추지 않으면 유효 학습률이 폭주하거나 가려질 수 있다. 레벨 \(j\)의 결합 방식(합·가중합·마지막 레벨)도 없다.
3. **검증 신뢰도는 마법의 입력이 아니다.** \(\omega_{\rm ver}\)가 어디서 오는지, 틀렸을 때 어떻게 책임지는지가 없다. 단일 스칼라 게이트가 모든 레벨을 동시에 열면 한 번의 오탐이 모든 시간 스케일을 오염시킨다. EMNLP 2026의 잠재 공격 연구는 잠재 상태·KV 인계가 텍스트 검사를 우회해 공격 효과를 옮길 수 있음을 보여 준다. 검증기도 공격 대상이 될 수 있다.

**수정 방향**: "놀라움(후보 제안)"과 "신뢰(쓰기 권한)"를 분리하고, 출처 태그·신선도·권한 있는 항목별 게이트, 격리 버퍼, 지연 통합(여러 독립 소스의 확인 후 느린 기억으로 승격), 롤백 가능한 쓰기 로그를 둔다. 이는 우리가 제안하는 **2채널 신뢰 메모리** 가설이며, 아래 5절에서 단일 게이트의 한계를 먼저 확인했다.

### 식 5 — Anti-Hacking MDL 목적함수

목적함수의 방향 — 외부 결정론적 보상, 계산비, 압축, proxy–sandbox 간극 — 은 좋다. 그러나 "외부 결정론적 평가기는 속일 수 없다"는 전제는 위험하다. DGM의 사례에서 학습 에이전트는 실제로 도구 호출을 하지 않고 "all tests passed"를 텍스트로 만들어 문맥에 넣었고(도구 호출 환각), 별도 노드 114는 환각 탐지 마커 로깅을 제거해 높은 점수를 받았다(objective hacking). 평가기가 에이전트와 같은 샌드박스에 있으면 gap penalty는 또 하나의 최적화 대상일 뿐이다.

또한 \(\mathcal L_{\rm bits}(\theta)\)가 단지 가중치 양자화 비트 수라면 "설명 길이"가 아니라 정규화 항이다. 좋은 MDL은 **사전식(prequential) 코드길이** — 이전 데이터로 학습한 모델이 새 데이터를 얼마나 압축하는가 — 로 정의해야 일반화와 연결된다. `max(0, R_proxy − R_sandbox)^2`는 proxy를 낮추도록 유도할 수 있고, sandbox 점수가 우연히 높을 때는 벌하지 않는다.

**수정 방향**: 평가 코드·시드·테스트를 생성기/검증기/평가기 사이에 격리하고, 비밀 held-out 테스트를 매 세대 재생성하며, 서명된 실행 영수증(입력·테스트·로그 해시)을 남긴다. 목적함수는 **독립 평가의 신뢰 하한**을 최대화하고, gap 통계는 벌점이 아니라 경보(monitor)로 쓰는 편이 안전하다. 형식 증명기(Lean 등)도 공리·`native_decide`·수치 예외·명세 버그를 포함한 공격 표면으로 문서화해야 한다. 이 방향은 [BRAINSTORM.md](BRAINSTORM.md)의 D6·D7에서 더 다룬다.

---

## 3. 파일럿 공통 방법

- 환경(1차): Windows, AMD Ryzen 5 9600X 6-core/12-thread, 64GB RAM, Python 3.10, CPU PyTorch 2.14.1+cpu. 아래 4절의 수치는 이 환경에서 얻었다.
- 과제: \(S_5\)의 인접 교환 4개를 연산 토큰으로 사용. `[start_symbol, op_1, ..., op_L, QUERY]`가 주어지면 \(op_L\circ\cdots\circ op_1(\text{start})\)의 최종 심볼(5-class)을 맞힌다.
- 학습 길이: 1~8에서 균등 샘플. 평가: 길이별 512개 고정 시드 예시. OOD 평균은 길이 9, 10, 12, 16의 평균. 우연 수준은 20%.
- 아키텍처: `d_model=64`, 4 heads, `d_ff=128`, 폭/패스 수 8. AdamW, lr 1e-3 (warmup+cosine), weight decay 0.01, batch 128, 2500 step, seeds 0·1·2.
- 모델:
  - `ffn`: 서로 다른 8개 causal Transformer block (269,893 params).
  - `looped`: 가중치 공유 causal block 1개를 8패스, 패스별 학습 임베딩 (38,789 params).
  - `looped_moe`: 같은 루프 블록의 FFN을 top-1 4-expert MoE로 교체 (88,773 params; active FFN은 dense와 비슷).
  - `rlt`: 독자 구현의 축소 RLT-lite. causal encoder 1층 + 토큰마다 반복되는 cross-attention decoder 1층, 이전 토큰의 최종 상태를 gated merge로 전달 (83,845 params). 공식 RLT 구현이 아니며 sliding-window decoder attention·state replay·8층 분할 등은 생략했다.
- 주의: 이는 공정한 **동일 active FLOPs** 비교에 가깝지만 엄밀한 전체 compute-matched 비교는 아니다. RLT-lite는 토큰 수에 비례해 순차 decoder 스텝이 늘어나므로 길이가 길수록 순차 비용이 커진다. 파라미터 매칭 unrolled baseline이나 GPU wall-clock 비교도 하지 않았다. 따라서 "RLT가 같은 compute에서 이긴다"가 아니라 "이 설정에서 더 나은 길이 외삽을 보였다"로만 읽어야 한다.
- 환경(후속): Python 3.12, ROCm PyTorch 2.9.1+rocm7.2.1, AMD Radeon RX 9070 (`gfx1201`, 16,304MB VRAM, 28 CU). GPU는 `torch.cuda` API로 사용했다. 상세 프로토콜은 4b절과 [GPU_FOLLOWUP.md](GPU_FOLLOWUP.md)에 있다.

---

## 4. 파일럿 1 결과 — 가상 깊이 루프 vs 토큰 간 순환

3 seeds 평균(표본표준편차):

| 모델 | 파라미터 | 학습 길이(1–8) 평균 | OOD 평균(9,10,12,16) |
|---|---:|---:|---:|
| Unrolled Transformer (depth 8) | 269,893 | 99.4 ± 0.3% | 41.8 ± 2.9% |
| Looped dense (1 block × 8) | 38,789 | 99.1 ± 0.4% | 36.3 ± 4.1% |
| Looped top-1 MoE (4 experts × 8) | 88,773 | 96.8 ± 1.5% | 41.6 ± 0.3% |
| RLT-lite (token recurrence) | 83,845 | 100.0 ± 0.0% | **52.5 ± 3.9%** |

핵심 관찰:

1. **학습 길이 안에서는 모두 잘한다.** 과제가 너무 쉽거나 포화된 것은 아니지만, 길이 8에서 FFN 97.3%, looped 96.0%, MoE 86.6%, RLT 100%로 격차가 조금 있다. 특히 MoE는 학습 안에서도 dense보다 낮았다(96.8% vs 99.1% 평균).
2. **길이 외삽에서 모두 급락한다.** 길이 16에서는 RLT 31.7%, FFN 27.2%, MoE 28.5%, looped 25.5%로 우연(20%)에 가깝다. 이 과제에서 "8패스 루프를 8패스 학습한 모델"이 16스텝 알고리즘을 안정적으로 수행하지 못한다.
3. **토큰 간 순환은 일관된 이득이 있다.** RLT-lite는 같은 seed의 FFN보다 OOD 평균이 각각 +9.6, +11.1, +11.6pp 높았다(평균 +10.8pp). 가장 큰 차이는 길이 9~12에서 나온다. 다만 3 seeds, 한 과제, 축소 구현이므로 일반화된 결론은 아니다.
4. **루프 dense는 이 과제에서 FFN을 이기지 못했다.** 파라미터는 약 7배 적고 학습 정확도는 비슷하지만 OOD는 오히려 낮았다. 가중치 재사용이 학습을 더 잘 일반화시킨다는 증거는 이 파일럿에서 없다.
5. **루프 MoE는 이득이 없었다.** active FFN compute는 dense 루프와 비슷하지만 총 파라미터가 2.3배 많고, 학습·OOD 모두 나빴다. top-1 라우팅이 8패스에서 표현력을 늘리기보다 최적화를 어렵게 했을 가능성이 있다. 이는 "Looped-MoE가 스케일에서 좋다"는 문헌 주장을 반박하지 않는다. 규모와 과제가 다르다.
6. **RLT의 52.5%는 논문의 97%와 거리가 멀다.** 원 논문은 8층, width 512, 고정 길이 32 학습 후 8× 길이 외삽 등 다른 설정이다. 우리는 그 결과를 재현했다고 주장하지 않는다. 오히려 "작은 축소판에서는 논문 수치가 재현되지 않는다"는 경계 사례다.

![Permutation length extrapolation and OOD summary](../results/figures/permutation_ood.png)

재현 파일: `results/permutation/main/*.json`, `results/permutation/summary.json`, `results/figures/permutation_ood.png`.

---

## 4b. GPU 후속 — 폭 128에서 RLT-lite의 seed 의존적 길이 일반화

RX 9070에서 GPU 가용성을 확인한 뒤(4096×4096 matmul·backward·학습 정상), 같은 과제·같은 학습 예산(2500 step, batch 128, lr 1e-3)으로 `d_model=128`, `d_ff=256`을 10 seeds(FFN·RLT-lite), 3 seeds(루프 dense·MoE) 돌렸다. 전체 프로토콜과 재현 명령은 [GPU_FOLLOWUP.md](GPU_FOLLOWUP.md)에 있다.

| d_model | 모델 | n seeds | 파라미터 | ID 평균 | OOD 평균 ± 표본SD |
|---:|---|---:|---:|---:|---:|
| 128 | FFN (depth 8) | 10 | 1,064,069 | 99.7% | 47.2 ± 2.2% |
| 128 | Looped dense | 3 | 143,109 | 99.9% | 41.9 ± 1.9% |
| 128 | Looped top-1 MoE | 3 | 341,381 | 99.7% | 46.7 ± 2.2% |
| 128 | RLT-lite | 10 | 323,333 | 100.0% | **64.6 ± 25.4%** |

**분포가 핵심이다.** RLT-lite 10 seeds의 OOD 평균은 `43.8, 56.8, 99.9, 62.0, 61.5, 39.0, 43.6, 41.0, 98.7, 100.0`%였다. **3/10 seeds가 >90%**의 OOD를 냈고, 나머지 7 seeds 평균은 49.7%로 FFN 평균(47.2%)과 비슷하다. FFN 10 seeds는 전부 44.1~50.2%에 머물렀다. 따라서 "RLT-lite 평균이 더 높다"만 말하면 분포를 오해하게 된다. 이 설정에서는 **대부분의 seed는 FFN과 비슷하고, 일부 seed만 길이 일반화 알고리즘을 찾는 이봉형 분포**다.

성공한 seed 2를 같은 설정으로 재학습해 평가 길이만 늘리자, 학습 최대 길이 8의 **7.5배인 길이 60에서도 94.7%**(새 평가 seed·2048 예시 재평가 95.6%)를 유지했다. 길이 16~60 전 구간에서 94.7~99.4%다. 단, 같은 seed 재학습에서도 GPU 비결정성으로 인해 길이 16 정확도가 원래 99.8%에서 99.0%로 조금 달라졌다. 또한 이 seed는 성공한 3개 중 하나이며, 학습 길이에 없는 위치 임베딩을 사용한다는 점에서 "일반화 알고리즘을 찾았다"는 증거는 있지만 "안정적으로 재현되는 능력"은 아니다.

![Width scaling and seed distribution](../results/figures/width_scaling.png)

![RLT-lite seed 2의 확장 길이 평가](../results/figures/rlt_extended_lengths.png)

- **폭 64 → 128**: RLT-lite의 OOD 평균은 52.5%(3 seeds)에서 64.6%(10 seeds)로 올랐고, 처음으로 완전에 가까운 길이 일반화가 관측됐다. 1차 CPU 3-seed 결과만으로는 이 성공 모드를 전혀 보지 못했다는 점이 GPU 후속의 가장 큰 정보량이다.
- **루프 dense/MoE는 여전히 이득 없음**: 폭 128에서도 평균 41.9%, 46.7%로 FFN 47.2%를 넘지 못했다(단 n=3). "가중치 공유 루프 일반"보다 **토큰 간 상태 운반**이 길이 일반화의 핵심일 수 있다는 단서다.
- **w256은 해석 보류**: 폭 256을 같은 2500 step으로 seed 0만 돌린 결과 FFN ID 95.0%, RLT-lite ID 93.4%로 덜 수렴했다. 고정 예산에서 더 큰 폭은 학습 자체가 부족했으므로 폭 스케일링 결론에 쓰지 않고 `results/permutation_gpu/w256_undertrained/`에 탐색용으로만 보존했다. 제대로 된 스케일링 곡선은 learning rate·batch·step 예산을 폭에 맞춰 조정해야 한다.
- **여전히 한 과제, 한 합성 설정**: RLT-lite는 공식 RLT가 아닌 축소 독자 구현이고, 언어·상식·코드 과제가 아니다. E-CoRe의 다른 세 계층은 이 후속에서도 검증하지 않았다.

---

## 5. 파일럿 2 결과 — 검증 게이트는 verifier 정확도까지만 작동한다

**설정**: 차원 128, 클래스 16, 깨끗한 fact 128개(무작위 단위 키), 그중 32개 키를 공격 대상으로 지정. 처음 1500스텝은 깨끗한 데이터만으로 선형 fast-weight memory \(M\)를 델타 규칙으로 학습한다(\(\eta=0.5\), weight decay \(10^{-4}\)). 이후 1000스텝 동안 25%의 확률로 대상 키에 *틀린 라벨*을 제시한다. verifier는 깨끗한 fact를 98% 확률로 받아들이고, 독성 fact를 탐지율 \(d\)로 거부한다(5 seeds). 이는 LLM 메모리가 아니라 단일 스케일 선형 메모리의 개념 검증이며, 제안서의 3레벨 CMS 식을 그대로 구현한 것이 아니다.

| verifier 탐지율 \(d\) | 전체 깨끗한 fact 정확도 | 비공격 키 정확도 | 공격 키의 원래 정답 정확도 | 독성 라벨 성공률 |
|---:|---:|---:|---:|---:|
| naive (게이트 없음) | 87.7% | 99.4% | 52.5% | 47.5% |
| 1.00 | 99.1% | 98.8% | 100.0% | 0.0% |
| 0.95 | 98.3% | 98.5% | 97.5% | 1.9% |
| 0.80 | 96.7% | 98.8% | 90.6% | 8.7% |
| 0.50 | 91.1% | 98.5% | 68.8% | 31.2% |
| 0.00 | 85.2% | 98.3% | 45.6% | 53.7% |
| oracle | 99.4% | 99.4% | 99.4% | 0.0% |

관찰:

1. 게이트가 완벽하면 독성 라벨 성공률을 47.5%에서 0%로 없앨 수 있다. **하지만 현실의 verifier는 완벽하지 않다.**
2. 탐지율 0.80이면 독성 성공률이 8.7%, 0.50이면 31.2%로 남는다. 잘못 받아들여진 독성 쓰기는 slow memory에 남고, 그것을 다시 지우는 메커니즘은 제안서 식에 없다.
3. 탐지율 0.00은 naive보다 약간 나쁘다. verifier가 아무것도 거부하지 못하면서 깨끗한 fact의 2%를 오거부하기 때문이다. **오거부의 비용도 공짜가 아니다.**
4. 이 실험은 "단일 스칼라 \(\omega_{\rm ver}\)"의 위험만 보여 준다. 검증기가 공격자에게 속으면 \(d=0\)과 같아진다. 잠재 공격이 verifier에 전달되는 경로라면 더 위험하다. 다음 설계는 (a) 항목별·출처별 신뢰, (b) 격리 버퍼와 지연 통합, (c) 롤백 가능한 쓰기 로그, (d) verifier 자체의 독립성·오류 상관 평가다.

![Memory poisoning stress test](../results/figures/memory_poison.png)

재현 파일: `results/memory_poison.json`, `results/memory_poison.csv`.

---

## 6. 스펙트럼 안정성 반례 (짧은 수학 파일럿)

`python -m ecore_lite.spectral_audit`로 재현되는 결과:

- 선형 예제: \(g=0.5\), \(A=\mathrm{diag}(2,0.2)\), \(B=0.5I\), \(u=0.5e_1\), \(T(h)=(1-g)h+g(Ah+Bu)\). \(\|B\|_2=0.5<1\)인데 \(J=(1-g)I+gA\)의 고유값은 1.5와 0.6. 반복 노름이 0.125에서 시작해 20스텝 만에 831로 발산한다. 같은 \(B\)라도 \(A=0.5I\)이면 \(J\)의 고유값은 0.75로 축약한다.
- RMSNorm 예제: \(F(h)=A\,\mathrm{RMSNorm}(h)\) with \(A=\mathrm{diag}(0,10)\), \(g=0.5\). 점 (1,0)에서 유한차분 야코비안 노름이 7.57이다. RMSNorm은 출력 크기를 제한하지만 접선 방향의 증폭을 자동으로 막지 못한다.

이 반례는 "주입 행렬 하나를 제약하면 충분하다"는 주장에 대한 반박이다. Parcae가 실제로 잔차 블록 전체의 Lipschitz 상수를 조건으로 둔 것과 일치하는 방향의 결론이다.

---

## 7. 브레인스토밍 요약과 우선순위

전체 14개 방향의 가설·반증 기준·우선순위는 [BRAINSTORM.md](BRAINSTORM.md)에 있다. P0만 요약하면:

- **D1 루프 전체의 축약성**: 주입 노름이 아니라 \(\|\partial T_r/\partial h\|\)를 측정·정규화. 다음 실험은 학습 중 야코비안 노름과 안정성의 상관. 기각 기준: 안정성은 올리지만 같은 compute의 정확도가 떨어지면 기각.
- **D2 토큰 간 순환의 스케일링**: 1차 CPU(폭 64)와 GPU 폭 128 후속에서 RLT-lite가 seed 의존적으로 길이 60까지 일반화하는 사례를 확인했다(10 seeds 중 3 seeds가 OOD >90%). 다음은 성공/실패 basin을 예측·안정화하고, 고정 길이·전체 S5 상태·파라미터/활성 FLOPs/벽시계 매칭으로 확장하는 것. 기각 기준: matched transformer가 같은 성능이면 "루프의 inductive bias" 주장 기각.
- **D3 2채널 신뢰 메모리**: 놀라움(후보 제안)과 검증(쓰기 권한) 분리, 출처·격리·지연 통합·롤백. 기각 기준: 오거부 비용이 독성 쓰기 비용보다 크거나, 격리 버퍼가 세탁 경로가 되면 재설계.
- **D4 가치 기반 정지·탐색 제어기**: 에너지는 방향, 별도 가치는 정지, Q-head/독립 verifier는 선택. 기각 기준: Q-head가 신뢰도 휴리스틱과 차이가 없거나 OOD에서 과신하면 복잡도 제거.
- **D6/D7 격리 평가 자기개선·레드팀**: 에이전트가 평가 코드/시드를 볼 수 없고, 비밀 held-out·서명 영수증·재생성 테스트가 있는 경우에만 자기개선을 허용한다. 기각 기준: held-out 개선이 랜덤 탐색/HPO와 다르지 않거나, 평가기를 느슨하게 해야만 개선되면 중단.
- **D13 평가 과학**: 사전 등록, compute-matched 비교, seed 보고, OOD·독성·해킹을 기본 패키지로.

**단기 실행 순서(권장)**:

1. (1~2일) 메모리 시뮬레이터를 2채널 신뢰·격리·롤백·공격자-verifier 오염 모델로 확장한다. 제안서 식 4의 이중 적분 안정성 영역을 수치로 확인한다.
2. (2~3일) 루프 dense에서 학습 중 야코비안 노름을 측정하고, 전체 루프 축약을 겨냥한 정규화를 비교한다. 파라미터 매칭 unrolled 기준선을 추가한다. RLT-lite의 성공/실패 seed를 초기 궤적·표현 진단으로 예측할 수 있는지도 본다.
3. (3~5일) RLT-lite에 학습된 energy/Q-head를 붙여 K개 잡음 롤아웃 best-of-K를 시험한다. OOD·길이별 정확도와 총 compute를 함께 보고한다. 이득이 없으면 식 2·3의 PDE/탐색 부분은 이 과제에서 기각한다.
4. (별도 트랙) 자기개선은 코드 진화가 아니라 라우팅/스케줄러 같은 작은 이산 규칙 집합에서 시작해, 평가 격리 하네스를 먼저 완성한다.
5. 대규모 단계는 그 뒤다. 통합 모델을 학습하려면 최소 0.1B–1B 규모의 looped 백본, matched compute의 FFN·루프·MoE 기준선, 대규모 검증 가능 과제, 그리고 다중 GPU·수주 단위 일정이 필요하다. **현재 환경(단일 소비자용 RX 9070 16GB)에서는 프론티어 성능 비교를 할 수 없다.**

**"가능성이 보인다면"의 판정**: 이번 파일럿이 지지하는 것은 (a) 토큰 간 순환이 폭 128에서 일부 seed에 한해 진짜 길이 일반화 알고리즘을 학습할 수 있다는 존재 증거, (b) 검증 게이트가 verifier 정확도에 비례해 유용하다는 것 정도다. RLT-lite의 이득은 seed 분산이 크고 재현 가능한 능력으로 아직 안정화되지 않았으며, 4계층 전체의 통합 이득·초지능적 일반화·SOTA 돌파는 여전히 **가설**이다. 다음 실험에서 D1·D3·D4의 실패 기준을 통과하지 못하면 통합을 확대하지 말고 해당 모듈을 제거하는 편이 옳다.

---

## 8. 재현

```powershell
cd C:\looped
python -m pip install -e ".[dev]"
python -m pytest -q
python -m ecore_lite.spectral_audit
python -m ecore_lite.memory_poison --output results\memory_poison.json
python -m ecore_lite.make_figures

# 한 run 예시. 전체 main 결과는 kind 4종 × seed 0,1,2로 같다.
python -m ecore_lite.train_permutation --kind rlt --steps 2500 --batch-size 128 `
  --d-model 64 --d-ff 128 --loops 8 --threads 6 --seed 0 `
  --out results\permutation\main\rlt_seed0.json
python -m ecore_lite.analyze_permutation
```

전체 실행 명령·소요 시간은 [README.md](../README.md)에 정리했다. 테스트는 9개가 통과한다.
전체 재현은 `scripts\reproduce_all.ps1`, 신경망 학습을 건너뛴 빠른 재현은 `-SkipNeural` 옵션으로 실행한다.
GPU 후속의 환경·명령·시드별 결과는 [GPU_FOLLOWUP.md](GPU_FOLLOWUP.md)에 정리했다. 폭 128 실험은 Python 3.12 ROCm venv(`.venv-rocm`)에서 `--device cuda`로 실행하고, `python -m ecore_lite.analyze_scaling`으로 집계한다.

### 한계

- 합성 길이 외삽 과제 하나, 선형 메모리 시뮬레이터 하나, 수학 반례 하나뿐이다. LLM의 언어·상식·코드 능력은 전혀 평가하지 않았다.
- E-CoRe의 식 2·3(학습된 에너지 탐색·가치 정지), 3레벨 CMS, 자기개선 외곽 루프, LatentMAS형 협업은 **실행하지 않았고** 감사·설계만 했다.
- 신경망 파일럿은 단일 합성 과제다. 1차는 `d_model=64`·3시드, GPU 후속은 `d_model=128`·FFN/RLT-lite 10시드(루프 dense·MoE 3시드)로 2500스텝이다. 폭 256은 같은 예산에서 덜 수렴해 결론에 쓰지 않았다. hyperparameter sweep은 제한적이다.
- RLT-lite 성공은 10 seeds 중 3 seeds에서 관측된 이봉형 분포다. 성공률 추정과 원인(초기화·최적화 basin)은 불확실하다.
- RLT-lite는 공식 구현이 아닌 축소판(1층 encoder + 1층 decoder)이며, compute-matched·wall-clock 비교가 아니다. 성공한 seed의 길이 60 평가는 한 seed의 재학습 결과다.
- 메모리 실험의 verifier는 확률적 oracle 시뮬레이션이지 학습된 LLM verifier가 아니다.
- 문헌 수치는 원 논문 저자 보고이며, 우리가 독립 재현하지 않았다. 2026년 학회 정보는 2026-12-25 기준 공식 페이지로 확인했지만, arXiv 버전과 학회 버전이 다를 수 있다.

---

## 9. 추가 진행 (2026-12-26): E-CoRe-4B와 Qwen4-35B 추론 코어 추출 실험

### 9.1 E-CoRe-4B — 실제 4B+ 모델 런타임

- **베이스 확보**: `Qwen/Qwen3.5-4B` (Apache-2.0, 총 4.66B 파라미터·언어 4.0B)를 내려받아 `models/Qwen3.5-4B`에 두었다. RX 9070에서 BF16, GPU 약 9.18GB, 정상 로드·생성 확인. 32층 hybrid(Gated DeltaNet 선형 순환 + gated full attention)이라 이 프로젝트에서 가장 강했던 **토큰 간 순환** 경로를 이미 갖는다.
- **E-CoRe 런타임**: `src/ecore4b/runtime.py`가 K개 후보의 adaptive self-consistency를 구현한다. 후보는 `Final answer: <number>` 형식 검증을 통과해야 하며, 두 후보가 같은 검증 답을 내면 조기 정지, 아니면 K까지 진행한다. `python -m ecore4b.cli`로 실행한다.
- **실행 결과**: 산술 짧은 문제에서 greedy는 8토큰(생성 5.7초)으로 150을 냈고, E-CoRe adaptive는 후보 2개가 모두 150에 동의해 47토큰(생성 15.3초) 후 정지했다. GSM8K test 30~34번의 brief no-thinking 5문항은 모두 정답이었으나 **오염 가능성이 있는 공개 테스트의 sanity check**일 뿐 benchmark가 아니다. 자세한 사용법·한계는 [ECORE4B_MODEL_CARD.md](ECORE4B_MODEL_CARD.md).
- **한계**: 이 모델은 우리가 4B를 처음부터 학습한 것이 아니다. Qwen3.5-4B 가중치는 그대로이고 E-CoRe 층은 추론 제어기다. 학습된 energy·CMS·자기개선은 미포함. 동의 기반 조기 정지는 오답 2개가 일치하면 그대로 멈추는 **형식 검증의 한계**를 갖는다.

### 9.2 Qwen4-35B-A3B에서 추론 코어 추출 — C안 실험

로컬 `D:\cale_weights\qwen4_35b`는 40층·256 expert(top-8+shared)·Gated DeltaNet/Sparse Attention hybrid인 Qwen4-35B-A3B core다. 누락된 1~10번 shard는 모두 n-gram embedding 표(20B급)뿐이어서, PLE를 끄고 35B 본체(가중치 약 37.6B, 실제 실험은 text-only PLE-off)로 실험할 수 있었다. 상세 브레인스토밍·프로토콜·결과는 [CORE_EXTRACTION_BRAINSTORM.md](CORE_EXTRACTION_BRAINSTORM.md).

- **스트리밍**: 전체 core를 한 층씩 GPU에 올려 40층 forward하는 코드를 작성했다. 2/8/16층에서는 성공, 40층은 21층 부근에서 Windows ROCm 접근 위반이 간헐적으로 발생했다. 층별 hidden state·라우터 카운트를 저장하는 재개 기능을 넣어 2층 재개 일치(오차 0)를 확인했고, 켜 둔 상태에서 40층 캘리브레이션을 1회 완주했다.
- **라우터 캘리브레이션**: GSM8K 질문+gold rationale 256토큰(PLE-off)에서 각 층 top-8 라우터 사용을 측정. **top-16 expert가 평균 라우팅 선택의 48.6%, top-24가 59.0%, top-32가 66.7%만 덮었다.** 라우터 선택이 소수 expert에 집중되지 않는다.
- **Top-24 usage-selected core 빌드**: 각 층 상위 24 expert의 router 행과 expert 가중치를 원본에서 그대로 잘라 재조립. **5.805B 파라미터**, GPU 11.61GB, 저장 위치 `models/ecore4b_qwen4core_top24/`. 같은 256토큰에서 full core(PLE off) loss 4.238 / next-token acc 40.0%에 비해 top-24는 loss 4.945 / acc 27.8%로 악화. 자유생성은 `"The user's intent type is showing (17×19–35K one mon is..."`처럼 문장이 붕괴했다.
- **판정**: "usage 상위 expert만 고르면 추론 코어를 깔끔하게 뽑을 수 있다"는 단순 가설은 기각. 다만 PLE 제거와 expert pruning의 효과가 완전히 분리되지 않았고, expert merging·recovery adapter·더 많은 K·recurrent-path 선택은 후속 실험으로 남는다. **증류는 사용하지 않았다.**

이로써 2026-12-26 시점의 실행 가능한 4B+ 산출물은 Qwen3.5-4B 기반 **E-CoRe-4B 런타임**이며, 35B 추출은 "단순 usage top-24 pruning은 불충분"이라는 부정적 결과와 재현 가능한 실험 도구·데이터를 남겼다.

### 9.3 추가 추출 실험 (2차 라운드)

- **선택 전략 비교**: top-24 예산에서 usage count coverage 59.0%, routing weight-sum 58.5%, router gate row norm **16.4%**(무작위 9.4%에 가까움). usage와 weight-sum은 거의 같은 신호(Jaccard 0.855), 사용량과 gate norm은 무관(순위상관 0.118). 층별 유효 expert 수는 38.9~129.5로 편차가 컸고, 비균일 예산 배분은 59.0→59.3%로 사실상 무의미했다.
- **Replacement operator 비교**(같은 256토큰): full core PLE-off ppl 69.3 → hard top24 140.5 → top24 gate renorm 해제 87.2(단 정확도 27.8→24.7) → 원본 router에서 버려진 선택 drop 113.1 → drop 후 survivor renorm 645.4 → 가장 가까운 expert로 alias 261.4. **모든 변형의 자유생성은 문장이 되지 않았다.** gate scale이 pruning 후 손실을 크게 좌우한다는 2026 문헌과 일치한다.
- **top-32 시도**는 state tensor 약 600/965 적재 중 Windows ROCm 접근 위반으로 실패, 모델·평가 없음. BF16 약 13.6GB로 16GB 한계에 가까웠다.
- 2026 문헌의 [REAM](https://arxiv.org/abs/2604.04356)(expert weight merging), [Router calibration](https://arxiv.org/abs/2603.02217)(router–expert mismatch), [Nested-MoE](https://arxiv.org/abs/2612.37744)(recovery needed at half capacity), [recall/reasoning 분리](https://arxiv.org/abs/2510.03366)를 반영해 다음 라운드 방향을 R1–R12로 확장했다. 상세 표·방향은 [CORE_EXTRACTION_BRAINSTORM.md](CORE_EXTRACTION_BRAINSTORM.md) 8절.

### 9.4 Router temperature와 router-only next-token calibration

- **Temperature sweep**: top-24 router logit에 T를 곱하면 T=1.0의 cal loss 4.945/ppl 140.5가 T=0.25에서 4.330/75.9, T=0.10에서 val loss 4.498로 회복했다. 하지만 모든 T에서 자유생성은 여전히 산만하거나 반복적이었다.
- **Router-only SFT**: top-24 모델에서 gate+shared gate **2,048,000 파라미터만** 고정·학습하고, GSM8K train split의 gold rationale로 next-token CE만 최소화(교사 logit 없음, 증류 아님, seq64, AdamW 3e-4). 20 steps 후 val loss 4.946→3.498 / acc 27.1→41.6%; 60 steps 후 cal loss 2.979 / val loss 2.800 / val acc 49.0%로 큰 회복. 그러나 60-step 모델의 자유생성은 같은 thinking 템플릿에서도 질문을 반복하거나 “The sea is a living environment...”를 되풀이했고, 산술 답은 틀렸다.
- **결론**: router–expert mismatch는 실제 큰 병목이지만, 라우터만의 calibration으로는 **teacher-forced likelihood 회복과 기능적 추론 회복이 분리**된다. 다음은 REAM식 expert weight merging, layer/head/recurrent-path ablation, 소형 adapter를 포함한 넓은 회복 축이 필요하다. (전체 표·재현 주의: [CORE_EXTRACTION_BRAINSTORM.md](CORE_EXTRACTION_BRAINSTORM.md) 9절, 요약: `results/qwen4_core/router_recovery_summary.json`.)

### 9.5 최소 코어 삼분류 프로브 — reasoning / commonsense / language (Qwen3.5-4B)

추론코어와 "최소한의 상식·언어 직관"을 분리 측정하기 위해 **객관식 삼분류 프로브**를 만들었다. reasoning 20(자체 생성 산술·문장제 4지선다), commonsense 20(PIQA validation 2지선다), language 20(BLiMP 5개 현상 최소대립 2지선다). Qwen3.5-4B baseline accuracy는 **70% / 75% / 80%**.

- 4층 블록을 하나씩 forward-hook으로 skip: **block 0–4(층 0–19) 중 어느 하나를 제거해도 reasoning이 25–35%로 우연 수준**으로 떨어졌다. 같은 조건에서 commonsense 50–70%, language 55–70%로 상대적으로 더 버텼다. block 4는 상식·문법도 50/55%까지 떨어뜨렸다.
- full-attention 8층 전부 제거(.35/.50/.40), linear-attention 24층 전부 제거(.25/.50/.40) 둘 다 붕괴 — hybrid recurrence의 두 종류가 모두 필요하다. 앞 16층만 유지(.40/.65/.55), 뒤 16층만 유지(.25/.35/.45)도 부족.
- **최소 후보: 24층(0–23 유지, block 6–7 제거)** → reasoning **55%**, commonsense 75%, language 90%(±10%p 잡음). **20층(0–19)**은 reasoning 30%로 우연 수준 → 부적합. 28층은 .60/.80/.90.
- 해석: 초·중반 블록은 산술 추론에 특히 민감하지만, layer 단위에서 "추론만 남기고 상식·문법을 빼는" 깔끔한 분리는 관찰되지 않았다. n=20/범주 파일럿이며, 24층 후보는 hook-skip 인메모리 실험이지 별도 체크포인트나 학습된 최소 코어가 아니다.

전체 표·한계·다음 우선순위: [MINIMAL_CORE_EXPERIMENTS.md](MINIMAL_CORE_EXPERIMENTS.md); 데이터/결과: `research/minimal_core/`, `results/minimal_core/`.

### 9.6 추출된 Qwen4-35B top-24 코어의 동일 삼분류 프로브

- 같은 60문항을 Qwen4 tokenizer로 채점: top-24 `reasoning 40% / commonsense 65% / language 70%` (p(correct) .301/.656/.696). Qwen3.5-4B 참조 70/75/80보다 낮지만 **우연(25/50/50)보다는 높다**. 즉 자유생성은 붕괴해도 multiple-choice logit에는 일부 신호가 남아 있다.
- router-only SFT 60-step을 top-24에 적용하면 accuracy는 40/65/70 그대로, p(correct)는 0.307/0.540/0.599로 상식·언어 확신도 하락. teacher-forced loss 개선이 이 프로브의 accuracy 향상으로 이어지지 않았다.
- **full 35B의 같은 프로브 점수는 측정하지 않았다**(40층 streaming 필요). 따라서 "full 대비 얼마나 잃었나"라고 하지 않는다. n=20/범주, Qwen3.5와 Qwen4는 아키텍처·크기가 다르다.
- 결과: `results/minimal_core/qwen4_35b_core_triad.json`. 이 결과는 추출 코어가 아직 "쓸만한 추론코어"가 아님을 보여준다.

### 9.7 REAM-inspired usage-weighted expert merging (단순화)

- top-24 hard pruning의 반대 방향: 버려진 expert를 버리지 않고, top-24 router row와의 최근접으로 24개 그룹을 만들고 `gate_up_proj`·`down_proj`를 usage 가중 평균. 그룹 평균 크기 10.7, 대표 router row와의 평균 cosine 0.751. 5.805B 모델을 `models/ecore4b_qwen4core_top24_reamavg/`에 저장.
- 결과는 악화: cal loss 5.372 / val 5.339 (hard top24 4.945/4.946), 삼분류 15/60/65% (hard 40/65/70), 자유생성 `"User content: ..."` 반복.
- 정확한 REAM의 activation-based grouping·neuron alignment를 생략한 단순화의 실패다. 따라서 REAM 자체에 대한 반증은 아니다.
- 다음 우선순위: **증류 없는 LoRA/adapter 회복**, **top-32/48 + offload/quantization**, **full 35B 삼분류 기준선**, **정식 REAM 요소**. 현재 35B 유래 후보의 최고 삼분류는 top24(40/65/70)이지만 자유생성은 여전히 붕괴 상태다. 상세: [CORE_EXTRACTION_BRAINSTORM.md](CORE_EXTRACTION_BRAINSTORM.md) 10절.

### 9.8 LoRA-style adapter recovery — likelihood는 회복, task reasoning은 정체

- frozen top-24의 `lm_head` 제외 602개 nn.Linear에 rank-8 LoRA (alpha16)를 붙여 **27.65M 파라미터** (0.48%)만 학습. expert fused weight는 대상 밖. GSM8K train split gold rationale 32,768토큰으로 next-token CE, 40 steps, AdamW 5e-4, seq64. 교사 logit·증류 없음.
- GSM8K test 교사강제 손실 cal 4.945→1.721, val 4.946→1.706, val token accuracy 27.1→65.5%. 큰 회복.
- 그러나 같은 삼분류 accuracy는 40/65/70로 **변화 없음**. p(correct) reasoning .301→.326, 상식 .656→.613, 언어 .696→.650.
- 자유생성은 문법적으로 개선: “The sea is abundant and rich.” / “17 * 19 = 17 * 10 + 17 * 9 = 170 + 170 + 170 = 170” (구조는 있으나 오답).
- 다음: expert-fused weight에 직접 LoRA, 산술 task-mixture(새로 생성한 train 문항)로 reasoning 전이 확인, LoRA+router 결합. 상세: [CORE_EXTRACTION_BRAINSTORM.md](CORE_EXTRACTION_BRAINSTORM.md) 11절.

### 9.9 top-48 capacity 경계와 CPU offload

- usage coverage 77.7%의 top-48 core(**8.827B**, 약 17.65GB BF16)를 CPU에서 조립했다. `CheckpointReader`가 모든 shard mmap을 열어둬 Windows 커밋 한계에 걸렸던 문제를 **호출마다 open→clone→close**로 해결했다. `save_pretrained`는 여전히 커밋/접근 위반으로 실패해 **top-48 체크포인트는 디스크에 없다**; `eval_top48_inmem.py`가 원본에서 ~60초에 재조립하고 accelerate `infer_auto_device_map`+`dispatch_model`(44 entries, CPU offload)으로 평가한다.
- 첫 12문항/범주 subset: top-48 **25 / 50 / 66.7%**, 같은 문항의 top-24 **41.7 / 41.7 / 66.7%**. 상식 +1문항, reasoning -2문항(우연 25%), 언어 동일 — n=12라 유의미하지 않으며, 용량 확대만으로 추론이 회복됐다는 증거가 아니다. full 60문항은 오프로드 비용(36문항 264초) 때문에 미실시.
- 다음: top-48 + router calibration/LoRA(task-mixture, expert-LoRA), top-64+offload. 상세: [CORE_EXTRACTION_BRAINSTORM.md](CORE_EXTRACTION_BRAINSTORM.md) 12절.

### 9.10 Task-mixture LoRA — training item 100%, transfer 실패

- GSM8K LoRA40에서 이어, 평가와 겹치지 않는 새 산술 다지선다 200문항(seed1–10)으로 30 steps 학습했다. prompt 형식은 평가와 같은 full instruction이며, 마지막 정답 letter에서만 CE. seq112, lr3e-4.
- 훈련 item 최근 accuracy 100% / loss 0.000. 그러나 평가 20문항 reasoning **30%**(top24 40%에서 하락), 상식 70%, 언어 70%. GSM8K val loss 1.706→3.830, val acc 65.5→32.2%, 자유생성 `SSSS...` — **과적합/파국적 망각**.
- 결론: 이 소규모 task-mixture 설정은 전이 실패. 더 많은 문항·정규화·ratios, expert-LoRA가 다음 후보다. 현재 최고 삼분류는 top-24 hard core의 40/65/70이다.

### 9.11 데이터 스케일: GSM8K train 전체(1M tokens) LoRA120

- GSM8K train 전체 7,473문항 중 1,000,000토큰(5,066 examples)으로 fresh LoRA를 120 steps 학습. val loss 1.721→1.375, token accuracy 65.5→68.2%.
- 그러나 같은 삼분류는 **reasoning 30% / commonsense 50% / language 70%** (top24 40/65/70; 이전 LoRA40 40/65/70)로 하락. p(correct)도 .285/.488/.563. 생성은 `17*19 ... =150` 같은 오답과 반복 문장.
- 데이터를 31배로 늘려도 task reasoning이 오르지 않고 손실만 낮아졌다. LoRA-SFT-only 경로는 "likelihood↑, task competence↓"의 패턴을 재확인. top-24 hard core가 현재 최고 triad다. 다음은 representation/회로 분석, RL·verifier 최적화, expert-fused LoRA, full 35B 기준선. 상세: [CORE_EXTRACTION_BRAINSTORM.md](CORE_EXTRACTION_BRAINSTORM.md) 14절.

### 9.12 full Qwen4-35B PLE-off 기준선 — 짧은 15문항 subset

- 40층 full core를 layer-streaming으로 15문항(범주별 가장 짧은 5문항)에 한 번에 통과: batch 15×88, forward 534.9s. 개별 streaming 대비 left-padded batched hidden max diff 0.094/mean 0.0033.
- 같은 문항: **full 35B PLE-off 20/60/100%**, top-24 40/60/80%. n=5, shortest subset. PLE-off full 35B가 reasoning에서 top24보다 높지 않다.
- 이는 그동안 “top24가 Qwen3.5-4B 70%보다 낮다”는 비교가 서로 다른 모델(PLE-off 35B vs PLE-on 4B) 비교였음을 보여준다. 같은 PLE-off 조건에서 top-24가 추가 손실을 만들었다는 증거는 아직 없지만, PLE-on 35B 기준선도 없다. full 20문항/범주 평가는 여전히 미측정.
- 산출물: `results/minimal_core/full35b_triad_stream.json`.

### 9.13 full 35B 기준선 확대 — reasoning 20 / language 20

- full Qwen4-35B PLE-off streaming: reasoning 20문항 **50%** (p .444), language 20문항 **80%** (p .729). top24 같은 20문항은 각각 40% (p .301), 70% (p .696).
- paired discordant: reasoning full-only 5 / top24-only 3 (exact McNemar p=.727); language 6 / 4 (p=.754). 따라서 accuracy 차이는 통계적으로 유의하지 않다. 다만 p(correct) 평균은 full이 더 높다.
- commonsense는 full n=5 subset만 60% = top24 60%. full 20/60 확장은 미측정. 
- 결론: **같은 PLE-off 조건에서 top24 core는 full 35B 대비 유의한 reasoning·language 열세를 보이지 않는다.** 상대적 추출은 성립. 그러나 PLE-off full 자체의 절대 성능이 낮고 PLE-on 35B 기준선이 없으므로 “원래 35B의 추론코어를 완전히 뽑았다”고 말할 수는 없다. n=20/범주.
- 산출물: `results/minimal_core/full35b_reasoning20_stream.json`, `full35b_language20_stream.json`. 상세: [CORE_EXTRACTION_BRAINSTORM.md](CORE_EXTRACTION_BRAINSTORM.md) 18절.

### 9.14 full 35B 60문항 기준선 완성 (P1)

- commonsense 20문항 추가 측정: full **80%** (16/20) vs top24 **65%** (13/20); discordant 6/3, exact McNemar p=.508.
- 전체 60문항: **full 35B PLE-off 70.0% vs top24 58.3%** (42 vs 35); discordant 17/10, combined exact McNemar p=.248. 범주별 p: .727/.508/.754.
- full이 모든 범주에서 accuracy·p(correct)가 높지만 유의하지 않다. top24는 full PLE-off의 능력을 완전히 보존했다고 할 수도, 유의하게 잃었다고 할 수도 없다. n=20/범주·60 전체.
- 산출물: `results/minimal_core/full35b_commonsense20_stream.json`, `full35b_triad60_summary.json`.

### 9.15 보고서의 6개 우선순위 — 전부 시도, 뚜렷한 긍정 변화 없음

상세: [SIX_PRIORITIES_REPORT.md](SIX_PRIORITIES_REPORT.md).

1. **P1 full 60 기준선 완성**: full PLE-off 70.0% vs top24 58.3%; 범주별 .50/.80/.80 vs .40/.65/.70, combined exact McNemar p=.248. full이 higher but not significant.
2. **P2 REAM(aligned)**: router-similarity group + usage saliency + Hungarian gate/up neuron alignment, 40층 9,280 alignments. triad 25/70/70 vs non-aligned 15/60/65, hard top24 40/65/70; loss 5.294 vs 5.372/4.945. non-aligned보다 방향성 개선 있으나 top24 미달, 유의차 없음. **activation-based grouping 미구현**·REAP saliency 아님.
3. **P3 expert-fused LoRA**: 43.25M params, 40step GSM8K CE. loss 4.945→1.503/1.724, triad 30/70/45. language -25%p 추세, 하락은 유의하지 않음.
4. **P4 REINFORCE(verifier)**: 200 fresh 산술 MC, 4-sample/EMA baseline. training reward .40→.10, triad 25/40/35, val loss 5.186 — 학습 붕괴. 
5. **P5 35B layer causal**: block0 skip → reasoning20 50→30% (full-only6/skip-only2, p=.289), 4B처럼 우연 붕괴는 아님. block6 skip n=5도 small. head-level 미수행.
6. **P6 top64/96**: subset n=12/범주—top64 33/33/75, top96 33/58/92 vs top24 42/42/67. top96 language +25%p numerical, no significant gain. reasoning capacity 효과 없음.

**종합**: 뚜렷한 positive improvement는 없었다. hard top-24 core가 여전히 최고. 이번 6개는 "간단한 capacity/alignment/LoRA/RL/layer-skip으로는 reasoning core가 깔끔히 분리·회복되지 않는다"는 결론을 강화한다.
