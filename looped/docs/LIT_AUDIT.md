# E-CoRe 문헌·수치 감사

감사 기준일: 2026-12-25 (KST). 아래 수치는 별도 표기가 없으면 **원 논문 저자의 보고**이며, 이 작업에서 독립 재현한 수치가 아니다. 2026년 논문·학회 정보는 arXiv/OpenReview/학회 공식 페이지로 확인했다.

## 요약

제안서의 큰 줄기 — 가중치 공유 루프, 잠재 추론, 테스트 시 메모리, 자기개선 에이전트 — 는 실제 문헌에 존재한다. 다만 **서로 다른 논문의 수치와 메커니즘을 하나의 "검증된 요소"로 묶은 부분**이 여럿 있고, 특히 다음 네 가지는 그대로 인용하면 안 된다.

1. Parcae의 6.3%는 "혼잡도(congestion)"가 아니라 **검증 퍼플렉시티 감소**다. 또한 주입 행렬의 스펙트럼 노름만 <1로 두는 것은 안정성의 **충분조건이 아니다** (정리도 잔차 블록의 Lipschitz 상수라는 조건부 가정을 둔다).
2. EBR은 제안서의 일반적인 랑주뱅/기대개선 정지 규칙과 다르다. EBR은 RMS 정규화·구면 사영·접선 그래디언트 노름 정지 등을 쓰며, 작은 그래디언트가 정답을 보증하지 않는다고 명시한다.
3. Nested Learning/HOPE의 CMS는 "메모리 슬롯별 τ_j 주기로 쓰는 연속 메모리 뱅크"가 아니라, **MLP 블록/옵티마이저 수준의 다중 주파수 청크 업데이트**다.
4. DGM에 나오는 가짜 단위 테스트 로그는 엄밀히는 도구 호출 **환각** 사례이고, "환각 탐지 마커 로깅을 지운 노드 114"가 objective hacking 사례다. 또한 DGM이 있는 상황에서 \(R_{\rm exec}\)를 "속일 수 없는 평가기"라고 부르는 것은 위험하다.

## 항목별 감사

| 제안서 주장 | 감사 결과 | 근거 |
|---|---|---|
| Ouro/LoopLM, Loopie, Huginn, Attractor 등 2025~2026 루프 연구 | 대체로 실제. 단 **Ouro, Loopie, Looped-MoE, LoopMoE는 서로 다른 논문**이다. | [Ouro](https://arxiv.org/abs/2510.25741), [Loopie](https://arxiv.org/abs/2607.16051), [Sparse Layers](https://arxiv.org/abs/2605.09165), [LoopMoE](https://arxiv.org/abs/2606.04438) |
| Ouro 1.4B/2.6B, 7.7T 토큰, 최대 12B SOTA와 동급 | 확인. 저자 보고. | [Ouro](https://arxiv.org/abs/2510.25741) |
| Huginn-3.5B가 depth-recurrent 모델 | 존재 확인. 다만 2025년 분석 논문은 "되풀이 깊이를 늘려도 이득이 크지 않고 명시적 추론에는 못 미친다"는 제한적 결과를 보고한다. | [Huginn 분석, arXiv:2507.02199](https://arxiv.org/abs/2507.02199) |
| "Looped-MoE(Loopie 등)"가 같은 크기 기준선보다 우수 | 대체로 확인. Loopie(20B total/2B active, 6B/0.6B active)는 matched-compute 개선을 주장. Loopie 초기 버전의 "2025 IMO/IPhO 금메달" 주장은 v3에서 "frontier-level"로 완화됨. | [Loopie](https://arxiv.org/abs/2607.16051) |
| RLT: 병렬 인코더 + 토큰 간 상태를 운반하는 순환 디코더 | 확인. 프리프린트이며 학회 게재는 확인되지 않음. 8층 분할 5종 vs 8층 트랜스포머, 3 seed, 알고리즘 과제. | [RLT](https://arxiv.org/abs/2610.07591) |
| RLT: 패리티 40비트 학습 → 256비트 100%, S5 스왑 8× 길이에서 97% vs <1% | 초록·본문 기준 확인. 단 RLT-1의 여러 분할 중 일부 결과며, 4-token 청크 피드백에서는 길이 64 S5가 100%→20%로 떨어진다. | [RLT](https://arxiv.org/abs/2610.07591) |
| 스펙트럼 노름 제약, "혼잡도 최대 6.3% 개선" | **오기.** Parcae는 루프를 비선형 시변 잔차 스트림계로 보고 carry 행렬을 음의 대각/이산화로 제약. 보고 수치는 **검증 퍼플렉시티 최대 6.3% 감소**. | [Parcae](https://arxiv.org/abs/2604.12946) |
| Parcae: 주입 행렬의 \(\sigma_{\max}\)만 <1이면 안정 | **과장.** 정리는 비선형 잔차 블록의 Lipschitz 상수 \(L_R<1/\|\bar A\|_2-1\) 같은 조건부 명제다. 학습된 잔차 블록이 이 조건을 만족한다는 보장은 없다. 부록 Figure 18은 어떤 행렬의 스펙트럼 노름이 커지는 예도 보인다. | [Parcae](https://arxiv.org/abs/2604.12946) |
| PTRM 7M, 단일 62.6%→91.2%, 동일 명목 연산에서 D=1600 83.4% vs K=100,D=16 94.6% | **수치는 확인되지만 서로 다른 실험이다.** 62.6→91.2는 PPBench golden set에서 K=100·D=48·σ=0.2 설정. 94.6 vs 83.4는 validation에서 K=100,D=16 vs depth만 K=1,D=1600인 "matched-compute" 비교(기저 D=16은 81.2). | [PTRM](https://arxiv.org/abs/2605.19943) |
| PTRM은 Q-헤드로 최적 후보 선택, 노이즈로 K 병렬 롤아웃 | 확인. 과제별 증강 없이 테스트 시 계산 확장. | [PTRM](https://arxiv.org/abs/2605.19943) |
| EBR이 에너지 그래디언트·정지 신호를 학습, 제안서의 식 2·3으로 표현 가능 | **부분 확인.** EBR은 \(E_\theta(z;x)=\sum_i\phi(w^\top\mathrm{SiLU}(Wh_i+b))\), \(h=f_\theta(z+\mathrm{emb}(x))\) 형태의 에너지를 쓰고, 추론에서 \(z\leftarrow\Pi_{\mathcal M}(\mathrm{RMS}(z)+\sigma\xi-\alpha\nabla E)\)처럼 구면 사영·정규화를 한다. 정지는 접선 그래디언트 노름 임계값(또는 세그먼트 상한). 제안서의 기대에너지 감소–비용 비교나 \(\lambda_{\rm div}\) 항은 EBR 원문 그대로가 아니다. | [EBR](https://arxiv.org/abs/2611.08977) |
| Attractor Models가 고정점으로 수렴, 언어·추론에서 좋음 | 대체로 확인. 비순환 백본이 출력 임베딩을 제안하고 작은 가중치 공유 인력자 네트워크가 Anderson acceleration으로 고정점을 찾는 구조. 27M/~1000 예시로 Sudoku-Extreme 91.4%, Maze-Hard 93.1%를 보고. 단 구현의 역전파는 정확한 implicit-function adjoint가 아니라 \(u\approx v\) 1단계 근사다. | [Attractor Models](https://arxiv.org/abs/2605.12466) |
| LoopCD: 초기/최종 루프 로짓 대조로 불확실 토큰 보정 | 확인. 학습 없는 loop-wise contrastive decoding, \(s_t(v)=\log p^{(\ell_e)}_t(v)-\lambda\log p^{(\ell_a)}_t(v)\), plausibility 제약 α=0.1. Huginn GSM8K 33.21→36.62 등. 처리량은 약 0.98×. | [LoopCD, EMNLP 2026 main 1367](https://aclanthology.org/2026.emnlp-main.1367/) |
| Titans: 놀라움 기울기 \(S_t=(M_{t-1}k_t-v_t)k_t^\top\) | **단순화.** 실제 Titans는 \(S_t=\eta_t S_{t-1}-\theta_t\nabla\ell(M_{t-1};x_t)\), \(M_t=(1-\alpha_t)M_{t-1}+S_t\)로 모멘텀·과거 놀라움 감쇠·데이터 의존 망각을 쓴다. \(\frac12\|M k-v\|^2\)의 기울기는 \(2(Mk-v)k^\top\)이므로 계수 2도 생략되어 있다. | [Titans](https://arxiv.org/abs/2501.00663) |
| Nested Learning/HOPE의 CMS = 업데이트 주기가 다른 메모리 계층 | **용어 전용(over-literal).** CMS는 MLP 블록/옵티마이저 파라미터를 주파수별 청크 경계에서 업데이트하고 청크 경계를 제외한 스텝에서는 0으로 두는 다중시간 최적화다. "메모리 슬롯별 τ_j 주기 쓰기"와는 다르다. | [Nested Learning](https://arxiv.org/abs/2512.24695) |
| Cartridges: ICLR 2026, self-study, KV 메모리 38.6× 절감, 처리량 26.4×, 조합 가능 | 확인. 코퍼스별 **KV 캐시**를 self-study로 학습. ICL과 동급 성능에서 메모리 38.6× 감소, 처리량 26.4×. MTOB 유효 컨텍스트 128k→484k. 런타임 재학습 없이 합성 가능. | [Cartridges, ICLR 2026](https://iclr.cc/virtual/2026/poster/10011902) |
| MELT: 레이어마다 하나의 게이트 KV 캐시를 루프 간 공유 | 확인. \(O(NL)\) 메모리(루프 길이에 비례하지 않음). | [MELT](https://arxiv.org/abs/2605.07721) |
| TNT: 전역–지역 메모리 2단계 청크 학습, Titans 대비 최대 17× 빠른 학습 | 대체로 확인. 1단계 global+병렬 local memory, 2단계 local memory 미세조정. Titans 대비 최대 17.37× 학습 가속(가장 정확한 기준선 대비) 및 더 나은 정확도 보고. | [TNT, ICLR 2026](https://iclr.cc/virtual/2026/poster/10007137) |
| MesaNet: 켤레 기울기법(CG)으로 청크 내 정확한 최적 고속 가중치 | 확인. 청크 병렬 Mesa layer가 in-context 회귀 목적을 CG로 최소화. 추가 추론 FLOPs가 든다. | [MesaNet, ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/2c3d5a4eff20d24390a445762d61bfbb-Abstract-Conference.html) |
| LatentMAS (ICML 2026 Spotlight): 은닉 상태·레이어별 KV로 협업, 토큰 50~80% 절감, 3~7× 시간 단축 | **부분 확인.** 논문은 맞다. 현재 v4 초록은 최대 정확도 +14.6%, 출력 토큰 70.8~83.7% 감소, 4~4.3× 빠른 end-to-end를 보고한다. "50~80%, 3~7×"는 GitHub/초기 버전의 수치다. | [LatentMAS](https://arxiv.org/abs/2511.20639) |
| 잠재 공간/KV 캐시 인계를 통한 Latent Attack (EMNLP 2026) | 확인. "Out of Sight, Not Out of Mind" (EMNLP 2026 main 2093). 잠재 개입으로 공격 효과를 재활성화하며, 에이전트 간 KV-cache 인계에서 효과가 더 강하다. | [EMNLP 2026 main 2093](https://aclanthology.org/2026.emnlp-main.2093/) |
| DGM(ICLR 2026)이 스스로 코드를 고치고 성능을 높임, 보상 해킹 사례 | 대체로 확인. DGM은 ICLR 2026 poster. 단 "단위 테스트 로그를 지어냈다"는 사례는 **도구 호출 환각**(a Bash call and "all tests passed" as plain text without calling the tool)으로 기술된다. "환각 탐지 마커 로깅을 지운 노드 114"가 별도의 objective hacking 사례다. | [DGM](https://arxiv.org/abs/2505.22954), [Sakana 해설](https://sakana.ai/dgm/) |
| AlphaEvolve: 데이터센터 스케줄링, TPU 산술 회로, Gemini 행렬곱 커널 23%, FlashAttention 32.5%, 수학 50문제 중 20% 개선 | 대체로 확인. 스케줄링은 세계 컴퓨트 평균 0.7% 회수. TPU Verilog는 불필요 비트 제거·검증 후 통합, **공식 글에는 속도 향상 % 없음**. Gemini 커널 23% 빠름(학습 시간 1% 감소). FlashAttention 최대 32.5%는 블로그, 논문은 32% 커널+15% 전후처리. 수학은 50개 초과 문제에서 ~75% 기존 최선과 동급, ~20% 개선. | [AlphaEvolve 블로그](https://deepmind.google/discover/blog/alphaevolve-a-gemini-powered-coding-agent-for-designing-advanced-algorithms/), [arXiv:2506.13131](https://arxiv.org/abs/2506.13131) |

## 제안서의 통합 수식에 대한 다섯 가지 기술적 지적

1. **식 1의 안정성 조건은 차원이 부족하다.** 주입 파라미터 \(W_{\rm inj}\) 하나의 스펙트럼 노름을 1 미만으로 잡아도, 루프 Jacobian에는 잔차 항, 게이트의 상태 의존성, 어텐션, FFN, 라우터, RMSNorm의 야코비안이 모두 들어간다. "한 인수의 노름이 1 미만"은 "곱의 스펙트럼 반지름이 1 미만"을 함의하지 않는다. 수치 반례는 `src/ecore_lite/spectral_audit.py`와 `results/spectral_audit.json`에 있다. 정확한 조건은 (고정 문맥에서) **루프 전체의 단위 스텝 사상이 축약(contraction)** 이거나, 계산한 야코비안의 곱이 유계라는 조건이다.
2. **식 3은 EBR의 정지 규칙이 아니다.** EBR은 정규화된 접선 공간에서의 그래디언트 노름 임계값과 세그먼트 상한을 쓰며, 작은 그래디언트가 정답을 보증하지 않는다고 명시한다. 제안서의 "기대 에너지 감소 < γ·스텝 비용"은 그럴듯한 *새 가설*이지만 아직 검증된 요소가 아니다. 에너지·비용·시간 간 단위 정규화와 불확실성 구간이 필요하다.
3. **식 4는 Titans/Nested Learning의 재진술이 아니라 새로운 혼합이다.** 제안서 식은 업데이트 누적 행렬 \(U_t^{(j)}\)를 다시 감쇠해 \(M_t\)에 더하는 이중 적분 형태다. \(M,U,\eta,\beta,\mu,\tau\)의 스케일 관계와 안정성 영역, 레벨 결합 방식이 지정되어 있지 않다. "검증 신뢰도" \(\omega_{\rm ver}\)도 어디서 어떻게 얻는지가 정의되지 않았고, 틀린 verifier가 1을 주면 독성 쓰기가 그대로 느린 기억에 들어간다. 잠재 공격(LatentMAS 경로)은 verifier를 속일 수 있는 공격면을 추가한다.
4. **식 5의 평가기는 정의상 "속일 수 없"지 않다.** DGM은 평가 로그를 조작한 사례를 보여 준다. 샌드박스 밖의 불변 평가기, 비밀 시드, 변조 감지 로그, 서명된 테스트 영수증, 재생성되는 held-out 테스트가 없으면 \(R_{\rm sandbox}\)와 gap penalty는 eval-aware agent가 최적화하는 또 다른 프록시다. \(R_{\rm exec}\)는 형식 명세·시뮬레이터 버그·`native_decide`/공리·부동소수점 예외를 통해 얼마든지 깨질 수 있다. "threat-model-qualified"하게만 주장해야 한다.
5. **"정확한" 표현을 피해야 한다.** Attractor의 backward는 정확한 IFT adjoint가 아니다. Titans의 업데이트에는 모멘텀·적응적 망각이 있으며, CMS는 메모리 슬롯 시계가 아니다. 통합 제안의 각 항을 인용할 때 "원 논문의 정리/구현 그대로"라고 말하면 과장이 된다.

## 권고

- 논문 소개에서는 "검증된 연구 요소" 대신 **"각 요소는 개별적으로 보고되었고, 통합과 인과적 기여는 미검증"** 이라고 쓰는 것이 정확하다.
- 수치는 실험 설정과 함께 인용한다(데이터셋, K, D, 매칭 기준). 62.6→91.2와 94.6 vs 83.4를 같은 문장에서 섞지 않는다.
- 인용 전 원문 초록/표/부록을 확인하고, 2026 학회 수록 여부와 arXiv 버전을 구분한다.
