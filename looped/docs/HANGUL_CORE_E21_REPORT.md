# HANGUL-CORE E21: 검증기 없는 self-consistency는 bracket에서 도움이 되지 않았다

작성일: 2026-12-26 (KST), 새 목표 Round 20

## 0. 한 줄 결과

E20의 적응형 빔은 **검증기**가 후보를 골라 주어 bracket OOD 답변률을 크게
올렸다(예: base RLT 72.55→82.19%). 그 검증기를 **제거하고** 코어 자체의
확률분포만으로 후보를 집계하는 self-consistency를 시도했다.

- 빔 폭 4→16→64→256으로 최종 상태별 확률을 합산해도 top-1 답 정확도는
  **전혀 변하지 않았다**: base 86.28%, wide 93.36%.
- 모든 폭에서 “최종 상태 확률 최댓값” 경로는 top-1 경로와 같았다
  (`selected_top1_rate = 100%`). 경로 전체 exact도 top-1과 같았다.
- 확률 샘플링(temperature 0.5·1.0·1.5, M=32, seed0 네 체크포인트)의
  다수결도 top-1과 거의 같고 일관된 개선이 없었다(±0.2%p 이내).

**결론: 추론 후보 수를 늘리는 것만으로는 부족하다.** E20의 이득은 후보를 더
본 것이 아니라 **검증기라는 정답 신호**가 골라 주었기 때문에 생겼다. 신호
없이 후보만 늘리면 확신을 재확인할 뿐이다.

## 1. 설계

`src/hangul_core/e21_self_consistency_eval.py`:

- 대상: `bracket_depth` OOD 640예시, E20과 같은 체크포인트.
  - base GRU·RLT seeds0–2 (6개)
  - wide GRU·RLT seeds0–1 (4개)
- 같은 로짓으로 빔을 W=4·16·64·256 실행하고, 후보 경로의 log-prob을
  최종 상태별로 합산(정규화하지 않은 확률 mass)해 가장 큰 최종 상태를 선택.
- 선택한 최종 상태에 이르는 후보 중 경로확률이 가장 높은 경로를 taken path로
  간주해 thought exact도 측정.
- 별도로 각 스텝의 softmax에서 M=32개 경로를 독립 샘플링하고 final state의
  다수결을 계산 (temperature 0.5·1.0·1.5). seed0 4체크포인트만.
- **검증기는 호출하지 않는다.** 지식은 상태 이름·정답 비교에만 사용.

## 2. 결과

### 빔 최종 상태 marginal vs top-1 (답 정확도)

| 코어군 | 체크포인트 수 | top-1 답 정확도 | W4 | W16 | W64 | W256 |
|---|---:|---:|---:|---:|---:|---:|
| base | 6 | 86.28% | 86.28% | 86.28% | 86.28% | 86.28% |
| wide | 4 | 93.36% | 93.36% | 93.36% | 93.36% | 93.36% |

- 모든 체크포인트·폭에서 `selected_top1_rate=1.0`: marginal 선택이 top-1 경로를
  바꾼 예시가 **하나도 없었다**.
- marginal path exact도 top-1 thought exact와 같았다(예: base GRU seed0
  93.91%, base RLT seed0 72.50%, wide RLT seed0 81.56%).
- 이는 E20의 검증기 답변률(예: base RLT 82.19%)과 비교하면 차이가 난다.
  E20은 검증기가 72.5%의 top-1 오류 중 일부를 실제로 골라냈지만,
  self-consistency는 그 후보들을 정답으로 승격할 신호가 없었다.

### 샘플링 다수결 (M=32, seed0)

| 체크포인트 | T=0.5 | T=1.0 | T=1.5 |
|---|---:|---:|---:|
| base GRU seed0 | 94.22% | 94.22% | 94.37% |
| base RLT seed0 | 76.41% | 76.56% | 76.25% |
| wide GRU seed0 | 97.66% | 97.66% | 97.50% |
| wide RLT seed0 | 84.06% | 84.22% | 84.22% |

차이는 ±0.2%p 이내로 일관된 개선이 아니다.

## 3. 왜 도움이 안 됐나 (현재 구조상 한계)

- 이 상태코어는 각 스텝의 상태 분포를 **독립적으로** 출력한다(이전에 예측한
  상태를 자기 입력으로 되먹이지 않음). 후보 경로의 확률은 각 스텝 확률의
  곱이고, 최종 상태 확률은 마지막 스텝 분포에서 대부분 결정된다.
- 따라서 빔으로 다른 경로를 여럿 모아도, 최종 상태 marginal은 이미 top-1이
  선택한 최종 상태에서 가장 크다. 상위 후보들이 코어의 오류를 “스스로”
  교정할 근거가 없다.
- **검증기·추가 관찰·정답 피드백 같은 외부 신호**가 있어야 후보들 사이에서
  정답을 구별할 수 있다. E20의 이득은 거기서 나왔다.
- 이 결과는 “self-consistency가 일반적으로 쓸모없다”가 아니라, 현재의
  비자기회귀적 구조·bracket 과제에서 **추론량만 늘리는 것**으로는 부족하다는
  것이다. 다양성 샘플링 전략·학습된 verifier·다른 모델 구조에서는 달라질 수 있다.

## 4. 새 지침과의 연결

- “필요하면 추론 단계를 늘려 정답에 다가가라”는 지침은 **유용한 신호가 있을
  때** 성립한다. E20은 검증기라는 강한 신호로 이득을 냈지만, E21은 신호 없는
  추가 계산이 이득이 없음을 보였다. 이는 “과추론 주의”의 또 다른 근거다.
- 다음에 추론량을 늘릴 때는 단순 후보 수가 아니라 **검증 신호 · 다양성 ·
  자기회귀적 중간 상태 피드백**을 함께 설계해야 한다.

## 5. 한계

- bracket_depth·같은 체크포인트만. color/box/number에서의 self-consistency는
  측정하지 않았다.
- beam marginal은 beam width 256까지. 더 넓은 빔·best-first·다양성 빔은
  시도하지 않았다. 샘플링은 seed0 4체크포인트, M=32, T 3종만.
- sampling 코드는 각 스텝 분포를 독립적으로 뽑는 현 core 특성에 맞춘 구현이며,
  자기회귀 샘플링이 아니다.
- 검증 신호 없이 정답을 선택하는 더 나은 방법(학습된 critic, 앙상블,
  상태 일관성 제약)은 아직 시도하지 않았다.
- E21 전용 unit test는 추가하지 않아 전체 테스트는 89 passed 그대로다.

## 6. 다음 라운드

1. **self-consistency가 도움되는 조건 찾기:** 자기회귀형/Looped 코어나
   다양성 있는 후보 생성에서 재시험.
2. **학습된 critic/self-verifier**: 외부 지식 전이표 없이 코어가 자기 후보를
   평가하도록 학습.
3. **미학습 새 규칙 귀납**, wide seed2·더 큰 코어.
4. E20/E21을 대화 매니저에 결합한 “더 생각해볼게요/확인할 수 없어요” 응답.

## 7. 재현 명령

```powershell
cd C:\looped
.venv-rocm\Scripts\python.exe -m hangul_core.e21_self_consistency_eval
.venv-rocm\Scripts\python.exe -m pytest -q
```

## 8. 산출물

| 내용 | 경로 |
|---|---|
| E21 평가 코드 | `src/hangul_core/e21_self_consistency_eval.py` |
| E21 요약 | `results/hangul_core/e21_self_consistency/summary.json` |
| 비교 E20 적응형 빔 | `docs/HANGUL_CORE_E20_REPORT.md`, `results/hangul_core/e20_adaptive/summary.json` |
| 전체 테스트 | 89 passed |

