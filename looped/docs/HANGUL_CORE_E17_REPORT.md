# HANGUL-CORE E17: 모호한·노이즈 예시에서의 숨은 규칙 추론

작성일: 2026-12-26 (KST), 새 목표 Round 16

## 0. 한 줄 결과

E16의 “깨끗한 예시 2개 → 규칙 100% 식별”을 일부러 어렵게 만들었다.
color_rewrite에서, 6개 코어 체크포인트(GRU·RLT seeds0–2) 모두:

- **예시 1개만:** 15예시 중 12예시가 후보 2개로 남는다. 강제 top-1 정확도는
  **60%**지만, 코어가 일관된다고 판단한 후보 집합은 **항상 gold 포함**
  (평균 1.8개). 애매한 경우 posterior는 두 후보에 0.5/0.5를 준다(과신하지 않음).
- **예시 3개 중 1개를 잘못된 결과로 오염:** 완전 일치(3/3) 후보는 **0개**.
  강제 top-1 정확도는 **60%**지만, **최다 일치(2/3) 후보 집합은 항상 gold 포함**
  (평균 1.8개). 이 경우에도 정답 후보의 평균 posterior는 0.60, argmax confidence는
  0.736으로 약간 과신한다.

따라서 이 상태에서 “코어가 늘 단일 규칙을 정확히 알아낸다”는 주장은 틀리다.
강한 추론코어의 올바른 출력은 **후보 집합 + 불확실성**이어야 한다.

## 1. 실험 설계

`src/hangul_core/induction_noise_eval.py`:

- 대상: color_rewrite 지식 팩(상태3·연산5), E1b GRU/RLT seeds0·1·2.
- 후보 판정은 모두 코어의 1-step logit/예측만 사용한다. 전이표는 데이터
  생성에만 사용하고, 추론에는 쓰지 않는다.
- **one_demo**: 상태 a에 대한 관찰 a→b 하나. 후보 op마다 코어의 1-step 예측이
  관찰과 같은지로 “일관 후보 집합(plausible set)”을 만든다.
- **noisy_three_demo**: 상태 3개를 모두 한 번씩 관찰하되 한 상태의 결과 하나를
  다른 값으로 바꾼다(각 오염 상태마다 가능한 대체 결과 2개 → 30예시).
  - 코어가 예측한 결과와 관찰이 정확히 일치하는 수를 셈;
  - 가장 많은 일치를 얻은 후보를 **top-vote 후보 집합**으로 정의.
- 지표:
  - `top1_exact_accuracy`: posterior argmax의 정확도.
  - `plausible_set_coverage`: 모든 관찰을 정확히 맞힌 후보 집합이 gold를 포함하는지.
  - `top_vote_set_coverage`: 최다 일치 후보 집합이 gold를 포함하는지.
  - `mean_plausible_set_size` / `mean_top_vote_set_size`: 후보 수.
  - `mean_true_posterior`: gold 후보에 배정된 posterior 평균.

## 2. 결과 (6 체크포인트 모두 동일한 집계)

### 2.1 예시 1개 — 진짜 모호함

| 지표 | 값 |
|---|---:|
| 예시 수 | 15 |
| top-1 정확도 | **60%** |
| 일관 후보 집합이 gold 포함 | **100%** |
| 평균 일관 후보 수 | 1.8 |
| 정답 후보 평균 posterior | 0.60 |
| argmax 평균 confidence | 0.60 |
| 평균 posterior entropy | 0.555 nats |

예: `빨강→파랑` 하나만 주면 그 관찰과 맞는 후보는 `다음 색`과 `빨강↔파랑` 두
개다. 코어 posterior는 두 후보에 각각 0.5를 준다. 어느 하나를 “정답”으로
말하면 맞을 확률은 50%다. 반면 `빨강→빨강`처럼 후보가 하나만 남는 관찰도 3개
있다.

### 2.2 예시 3개 중 1개 오염

| 지표 | 값 |
|---|---:|
| 예시 수 | 30 |
| 완전 일치(3/3) 후보 포함 gold | **0%** (평균 0개) |
| **최다 일치(2/3) 후보 집합의 gold 포함** | **100%** |
| 평균 최다 일치 후보 수 | 1.8 |
| 최다 일치 후보가 유일한 비율 | 20% |
| 강제 top-1 정확도 | **60%** |
| 정답 후보 평균 posterior | 0.60 |
| argmax 평균 confidence | 0.736 |
| 평균 posterior entropy | 0.489 nats |

예시 3개 중 2개만 믿을 수 있을 때 “정확히 맞는 후보”는 없을 수 있다. 그러나
**일치 수 최대인 후보 집합**은 30/30 gold를 포함했다. 단 후보가 평균 1.8개라
단일 규칙으로 답을 내면 맞을 확률은 약 60%이고, 최다 일치 후보가 하나로
좁혀지는 경우는 20%뿐이다.

## 3. 해석

- **모호성을 인식하는 것은 추론 강화의 일부다.** E16의 “후보 argmax 선택”을
  그대로 약한 증거에 쓰면 틀릴 수 있다. posterior argmax confidence가
  실제 정확도보다 높은 경우(noisy: .736 vs .60)가 있어 과신 경향도 보인다.
- 코어는 one-demo에서 posterior 0.5/0.5를 줘서 “증거가 부족해 둘 다 가능”을
  비교적 잘 표현한다. 이는 단순 정답 암기가 아니라 증거에 따른 불확실성
  표현의 가능성을 보인다.
- Noisy 조건에서는 완전 일치 후보가 없으므로, 엄격 일관성 대신 “일치 수 최대”
  같은 오류 허용 추론이 필요하다. 이 규칙으로 gold가 항상 후보 집합에 남았다.
- 그러나 **정확히 하나로 규칙을 식별하는 것은 증거가 1개이거나 오염된 경우
  거의 불가능**하다. “자의적 추론”으로 없는 확신을 만들면 강한 추론이 아니라
  환각이다. 다음 응답은 후보·불확실성을 정직하게 제시해야 한다.

## 4. 한계

- color_rewrite(상태3·연산5)만. number_mod10은 single demo만으로 연산이
  유일하게 결정되고, box·branch·bracket은 미실험.
- 15 one-demo +30 noisy examples의 작은 합성 세트.
- “노이즈 1개”만 가정했다. 노이즈율이 더 높거나, 오류가 2개이거나, 관찰 누락·
  확률적 결과인 경우는 미실험.
- `top_vote_set`은 후보 집합에 gold가 100% 포함됐지만, 그 크기 1.8개로
  정확히 식별하지는 못한다. 후보 집합을 어떻게 사용자에게 설명·활용할지는
  아직 구현하지 않았다.
- posterior calibration의 정식 지표(ECE·Brier)나 신뢰도 보정은 하지 않았다.
  “mean_true_posterior=.60, accuracy=.60”은 평균만 본 것.
- E16 2-demo·반복4/8 성공은 여전히 유효하지만, 이 E17 조건까지 확장되지
  않는다.

## 5. 다음 라운드

1. **불확실성 인지 추론 출력:** 후보 집합과 posterior를 반환하고, 유일할 때만
   단일 답을 말하며, 모호하면 “후보가 둘입니다”라고 응답하는 인터페이스.
2. **noise-robust inference:** hard-vote·mixture likelihood·검증기/추가 예시
   요청 정책 비교.
3. **미학습 규칙 귀납:** 학습한 5개 밖의 새로운 permutation을 예시로 배우기.
4. E16의 규칙 선택 이유 한국어 설명 생성; wide seed2·E6 재정렬.

## 6. 재현 명령

```powershell
cd C:\looped
.venv-rocm\Scripts\python.exe -m hangul_core.induction_noise_eval
.venv-rocm\Scripts\python.exe -m pytest -q
```

## 7. 산출물

| 내용 | 경로 |
|---|---|
| E17 평가 코드 | `src/hangul_core/induction_noise_eval.py` |
| E17 요약 JSON | `results/hangul_core/e17_induction_noise/summary.json` |
| E16 규칙 추론 | `src/hangul_core/induction_task.py`, `docs/HANGUL_CORE_E16_REPORT.md` |
| 전체 테스트 | 87 passed (E17 전용 unit test는 아직 없음) |

