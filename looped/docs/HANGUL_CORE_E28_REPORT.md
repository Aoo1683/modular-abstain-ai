# HANGUL-CORE E28: D₇ 사전학습 → affine 전이와 rehearsal

작성일: 2026-12-26 (KST), 새 목표 Round 26

## 0. 한 줄 결과

E27의 D₇(이동·반사) 능력이 affine 49함수로 전이되는지, 단, **affine test에
속한 함수가 사전학습에 새지 않도록** affine train에 속한 D₇ 함수 9개만으로
사전학습했다.

- 사전학습 직후 affine held-out(12함수): **40.70%** (E26 같은 split 기준 31.39%)
- 표준 affine fine-tune 후: 33.35% (이득 상당 부분 소실)
- **D₇ rehearsal 50% fine-tune**: **37.90%** (이득 부분 유지)
- 그러나 전이는 **D₇ 부분집합(5 held-out 함수)에 집중**:
  사전학습 직후 D₇ 부분 **70.48%**, 비D₇ 7함수 **19.44%**
- 일반 affine 규칙을 새로 배웠다기보다, D₇ 계열 규칙의 일반화를 일부 보존한
  결과다. E26의 31.4% 대비 소폭이지만 통계적으로 불안정한 개선.

## 1. 설계 — 누수 없는 curriculum

`src/hangul_core/e28_curriculum_eval.py`:

- E26 `affine_split`의 train 37·test 12를 그대로 사용.
- D₇ 함수 14개 중 **affine train에 속한 9개**만 사전학습:
  `(1,1),(1,2),(1,4),(1,5),(6,0),(6,1),(6,2),(6,4),(6,6)`.
  - affine test 12에는 D₇ 함수 5개·비D₇ 함수 7개가 있음.
  - 사전학습 함수 집합과 affine test 함수 집합의 교집합은 0임을 단언.
- 사전학습: 9함수 ×294 = **2,646 에피소드**, 1,500 steps, lr1e-3.
- 이후 두 갈래:
  1. **표준 fine-tune:** affine train37(10,878 에피소드), 2,500 steps, lr3e-4
  2. **rehearsal 50%:** fine-tune 배치의 50%를 affine train, 50%를 D₇
     사전학습 에피소드로 섞음, 1,500 steps, lr3e-4
- 같은 pretrain 모델을 복사해 두 갈래를 학습; seeds0·1·2.
- 모델은 E26과 같은 `InContextPermutationCore(n_states=7,max_pos=5)` 69,063 파라미터.

## 2. 결과

| 단계 | affine held-out 전체(12함수) | D₇ 부분(5함수) | 비D₇(7함수) | affine train |
|---|---:|---:|---:|---:|
| E26 같은 split 참고 (from scratch, 3 seed 평균) | 31.39% | 32.72% | 30.43% | ~54% |
| **D₇ pretrain 직후** (3 seed 평균) | **40.70%** | **70.48%** | 19.44% | — |
| 표준 affine fine-tune | 33.35% | 33.27% | 33.41% | 63.12% |
| **D₇ rehearsal 50% fine-tune** | **37.90%** | 46.44% | 31.79% | 57.49% |

### seed별 (affine held-out 전체)

| seed | pretrain 직후 | 표준 fine-tune | rehearsal50 |
|---:|---:|---:|---:|
| 0 | 46.80% | 32.48% | 39.97% |
| 1 | 28.66% | 30.92% | 33.99% |
| 2 | 46.66% | 36.65% | 39.74% |

우연 수준 14.29%, 정확 후보열거 해법 100%.

## 3. 해석

- 사전학습 직후 D₇ 부분은 70.48%로 E26 baseline(32.72%)보다 크게 높다.
  이는 D₇ 사전학습이 **같은 함수족의 held-out 함수 일반화**를 일부
  가능하게 한다는 E27의 관찰과 일치한다.
- 그러나 비D₇ affine 함수는 19.44%로 우연(14.29%)보다 조금 높은 정도.
  **전이의 대부분은 “D₇ 계열” 안에서 일어난 것**이지 affine 일반화가 아니다.
- affine train37 전체로 fine-tune하면 D₇ 이득이 33.27%로 무너진다.
  rehearsal 50%는 D₇ 부분 46.44%·비D₇ 31.79%로 균형을 잡아 전체 37.90%를
  유지한다.
- E26 같은 split 참고치 31.39%→37.90%는 +6.5%p지만, E26과 E28의 학습률·
  스케줄이 완전히 같지 않고(표준 fine-tune 2,500@3e-4 vs E26 2,500@1e-3)
  seed 수도 3개뿐이므로 **엄격한 동일 조건 비교는 아니다**. 사전학습 후
  zero-shot 40.7%가 일관된 이득의 핵심 관찰이다.
- E26→E28은 “transient transfer, quickly forgotten”이라는 교훈을 준다.
  귀납 능력을 지속적으로 보존하려면 rehearsal·정규화·표현 설계가 필요하다.

## 4. 한계

- affine split은 E26과 같은 단일 split, held-out12함수(그중 D₇ 5, 비D₇7)뿐.
  여러 split·신뢰구간·leave-one-out 없음.
- seed 편차가 크다: pretrain 직후 28.7~46.8%. 3 seed 평균은 불안정한 추정치.
- E28의 affine fine-tune은 E26과 초기화·learning rate·schedule이 다르므로
  “전이로 기인한 정확한 상승분”을 깔끔하게 분리하지 못했다.
  같은 schedule에서 from-scratch baseline을 학습하지 않았다.
- rehearsal 비율(50%)·steps(1,500)·lr은 seed0 탐색 후 고른 것이며,
  validation split으로 튜닝한 것이 아니다.
- 모델 저장은 하지 않았고(요약 통계만), 추가 seed·다른 함수족·다른 modulus·
  비순열 함수로의 전이는 미시험.
- 한국어 표면·대화·증거 게이트·confidence 보정 없음.
- 전부 작은 toy(p=7, 69k params, single architecture) 실험.

## 5. 다음 라운드

1. **동일 schedule의 from-scratch baseline**으로 curriculum 이득을 엄밀히 분리.
2. **여러 split/LOO**로 D7·affine 불안정성의 신뢰구간 측정.
3. **귀납 편향 강화**: relational feature(차이/합), regularization/dropout,
   더 큰 모델, 반복 추론으로 seed 편차 줄이기.
4. 작은 성과를 한국어 “예시 2개와 질문” 과제로 전환하고 confidence/보류 정책 결합.

## 6. 재현 명령

```powershell
cd C:\looped
.venv-rocm\Scripts\python.exe -m hangul_core.e28_curriculum_eval
.venv-rocm\Scripts\python.exe -m pytest -q
```

## 7. 산출물

| 내용 | 경로 |
|---|---|
| E28 curriculum 평가 | `src/hangul_core/e28_curriculum_eval.py` |
| E28 결과 | `results/hangul_core/e28_curriculum/summary.json` |
| E26 동일 split 참고 분해 | `results/hangul_core/e28_curriculum/e26_reference_breakdown.json` |
| D₇·affine 자료 | `src/hangul_core/dihedral_induction.py`, `affine_induction.py` |
| 전체 테스트 | 98 passed (E28 전용 테스트는 아직 없음) |
