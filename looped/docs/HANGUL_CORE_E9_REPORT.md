# HANGUL-CORE E9: 수 세기·덧셈 상태기계 `number_mod10`와 RLT 지연 일반화

작성일: 2026-12-26 (KST), 새 목표 Round 8

## 0. 한 줄 결과

네 번째 과제로 **한국어 수 이름 10상태(영~구)와 mod 10 산술 연산 5종**
(`+1,+2,+3,-1,-2`)을 추가했다. 같은 2000×256 예산·3 seeds에서:

- **GRU**: ID 512·OOD 640(길이 9·10·12·16·24) 모두 **검증정답 100%**.
- **RLT**: ID 99.54%지만 OOD는 **13.59 ± 2.71%**(10-class 우연 수준)로 실패.
- 그러나 RLT를 **6000-step cosine 일정**으로 늘리자 3 seeds 평균 OOD
  **99.01 ± 1.21%**로 회복했다(개별 100%, 97.66%, 99.38%). 학습 로그상
  ID가 먼저 100%에 도달한 뒤에도 OOD가 한참 낮다가 3500–5500 부근에
  급상승하는 **지연 일반화**가 나타났다.

즉 이 과제는 RLT의 구조적 불가능이 아니라 **현재 예산에서의 샘플 효율·
일반화 시점 문제**를 드러냈다. 작은 3–6상태 과제의 100%가 더 큰 상태공간·
긴 수열로 자동 확장되지 않는다.

## 1. 과제 정의 (`knowledge/ko_number_v1.json`)

- 상태 10: `영(0), 일(1), 이(2), 삼(3), 사(4), 오(5), 육(6), 칠(7), 팔(8), 구(9)`.
- 연산 5: `1을 더해`, `2를 더해`, `3을 더해`, `1을 빼`, `2를 빼`.
  모두 `(s + delta) mod 10`, 모든 연산이 10상태 permutation.
- compact 예:
  `시작: 칠 / 규칙: 1을 더해, 1을 빼, … / 마지막 수는?`
- 자연문 예: `시작 숫자는 칠 이야. 아래 규칙을 순서대로 적용해. … 마지막 수는 뭐야?`
- 정답·생각은 `<생각>칠→팔→…</생각><답>육</답>` 형식.
- `src/hangul_core/number_data.py`: train 512(길이1..8×64), ID 512(1..8×64),
  OOD 640(9·10·12·16·24×128), compact/natural 각각.
- `train_color_core.py --task number --knowledge knowledge/ko_number_v1.json`로
  기존 상태코어 학습기·실현기·검증기를 재사용.
- `task_registry.py`·CLI·analyzer에 `number_mod10` 추가.

## 2. 프로토콜

- 코어: `GRUStateCore(n_states=10, n_operations=5, d_model=64, hidden_size=128)`
  **85,066 파라미터**; `RLTStateCore(n_states=10, n_operations=5, d_model=64,
  n_heads=4, d_ff=128, max_pos=32, init_scale=0.5)` **82,442 파라미터**.
- 기본 비교 예산: 2000 steps × batch256, AdamW lr1e-3·wd.01, warmup5% +
  cosine, clip1.0, seeds0·1·2, GRU CPU 1thread, RLT GPU.
- RLT 추가 실험: 같은 seed0·1·2을 **6000 steps cosine schedule**로 연장.
  (2000 schedule와 LR 감쇠 전체 길이가 다르므로 “같은 LR에서 단순 연장”이
  아닌 “더 긴 학습 예산” 비교다.)
- 10-class 우연 답 정확도: 10%.

## 3. 결과

### 3.1 같은 2000 step 예산 (3 seeds)

| 코어 | 파라미터 | ID 검증정답 | OOD 검증정답 | OOD 답 정확도 | OOD 상태토큰 |
|---|---:|---:|---:|---:|---:|
| GRU | 85,066 | 100% | **100%** | 100% | 100% |
| RLT | 82,442 | 99.54% | **13.59 ± 2.71%** | 21.04% | 73.02% |

RLT seed별 OOD 검증정답: seed0 **10.47%**, seed1 **15.16%**, seed2 **15.16%**.
RLT OOD 길이별 평균:

| 길이 | OOD 검증정답 |
|---:|---:|
| 9 | 48.4% |
| 10 | 17.2% |
| 12 | 2.3% |
| 16 | 0% |
| 24 | 0% |

GRU는 모든 길이 100%, 자연문 OOD도 100%다. RLT의 자연문 OOD는 compact와
같은 13.59%였다.

### 3.2 RLT 6000-step 확장 (3 seeds)

| 코어·예산 | ID 검증정답 | OOD 검증정답 | OOD 답 정확도 | OOD 상태토큰 |
|---|---:|---:|---:|---:|
| RLT 2000 | 99.54% | 13.59 ± 2.71% | 21.04% | 73.02% |
| **RLT 6000** | **100%** | **99.01 ± 1.21%** | 99.11% | 99.77% |

6000-step RLT seed별 OOD 검증정답: seed0 **100%**, seed1 **97.66%**,
seed2 **99.38%**. 길이별 평균은 9/10/12=100%, 16=99.0%, 24=96.1%.

학습 중 probe 로그의 OOD 생각 전체일치(각 seed):

| step | seed0 | seed1 | seed2 |
|---:|---:|---:|---:|
| 2000 | 38.4% | 27.0% | 18.9% |
| 3000 | 55.3% | 75.5% | 49.7% |
| 3500 | 93.0% | 98.8% | 68.4% |
| 4000 | 99.5% | 99.2% | 88.7% |
| 6000 최종 | 100% | 97.7% | 99.4% |

ID는 각 seed에서 더 일찍 100%에 가까워졌지만 OOD는 이후에 급상승했다
(예: seed0 step3000 ID 답 100%대, OOD 생각 55.3%). Adam/cosine LR이 낮아지는
후반부에 OOD 일반화가 열리는 전형적인 **grokking-like delayed generalization**
패턴과 일치한다. 원인을 엄밀히 분해한 것은 아니다.

## 4. 해석

- **과제 확장은 공짜가 아니다.** 3–6상태·길이≤16이던 E1/E2/E7과 달리
  10상태·길이24에서는 같은 예산의 RLT가 OOD에서 우연 수준이었다.
  “모듈형이면 어떤 과제든 100%”라는 주장을 하지 않는다.
- **GRU가 이번에는 샘플 효율이 훨씬 좋았다.** 500스텝 이전에 OOD 100%에
  도달했고 3 seeds 모두 유지. RLT는 3500–5500 부근에서야 따라왔다.
- **RLT의 실패는 고정된 구조적 한계가 아니다(현재 증거 범위).** 6000-step
  예산에서 세 seeds 평균 99.0%로 회복. 더 긴 학습·다른 안정화/위치 표현이
  가능하며, “RLT는 수 과제를 못한다”고 일반화할 수 없다.
- 이 결과는 **예산 통제의 중요성**을 보여준다. 2000-step에서 RLT를 보고
  구조적 우열을 결론지으면 오판이다. E1–E8 결과도 “해당 예산 범위”로 읽어야.
- `number_mod10`은 한국어 수 이름을 쓰는 합성 원형 산술 상태기계이지,
  일반 산술·수학 문장제·자릿수 올림 이해가 아니다. 연산은 크기 10 순환군의
  유한 상태 전이로 표현된다.

## 5. 한계

- `number_mod10`은 mod 10 순환 연산만 있다. 자유로운 수 표현, 받아올림,
  곱셈, 중첩 연산, 수학 문장제가 아니다.
- RLT 6000-step은 seed0의 점프 관찰 뒤 **사후 확장**한 실험이며, 세 seeds를
  모두 돌렸지만 다른 LR 일정·초기화·모델 폭 탐색은 없다.
- 6000-step 결과도 seed1은 97.66%, 길이24는 96.1%로 완전하지 않다.
- E9에는 학습 파서를 붙이지 않았고(정규식 지식 팩 파서 사용), E6 빔 재정렬도
  적용하지 않았다. RLT 2000-step 오류를 재정렬이 회복할 수 있는지는 미검증.
- 천장 효과가 큰 GRU의 100%와 RLT의 13.59%는 이 과제·예산에서의 차이를
  보여주지만, 코어의 **일반적 우열**은 아니다.
- 상태·연산·한국어 표현은 여전히 사람이 작성한 작은 합성 팩이다.

## 6. 다음 라운드

1. **표면 변형 증강/형태 특징**으로 branch·color 학습 파서의 미학습 조건
   어휘 취약성(75%) 개선.
2. 6000-step RLT도 100%에 못 미치는 seed1·길이24의 잔여 오류 분석
   (첫 오류 위치, E6 재정렬 가능성).
3. **작업기억/스택·자릿수 올림** 같은 더 어려운 과제로 확장.
4. 코어 선택 휴리스틱: 어느 조건에서 GRU/RLT를 선택할지, 샘플 효율 곡선과
   early-stopping 기준.

## 7. 재현 명령

```powershell
cd C:\looped

# 2000-step seed0 (GRU는 --core gru --threads 1 --device cpu)
.venv-rocm\Scripts\python.exe -m hangul_core.train_color_core `
  --task number --knowledge knowledge\ko_number_v1.json `
  --core rlt --steps 2000 --batch-size 256 --lr 1e-3 --weight-decay 0.01 `
  --warmup-frac 0.05 --seed 0 --eval-every 250 --log-every 400 `
  --eval-batch-size 256 --device cuda `
  --out results\hangul_core\e9_number\rlt_seed0.json `
  --save-model results\hangul_core\e9_number\rlt_seed0.pt

# 6000-step RLT seed0
.venv-rocm\Scripts\python.exe -m hangul_core.train_color_core `
  --task number --knowledge knowledge\ko_number_v1.json `
  --core rlt --steps 6000 --batch-size 256 --lr 1e-3 --weight-decay 0.01 `
  --warmup-frac 0.05 --seed 0 --eval-every 500 --log-every 1000 `
  --eval-batch-size 256 --device cuda `
  --out results\hangul_core\e9_number_long6000\rlt_seed0_long6000.json `
  --save-model results\hangul_core\e9_number_long6000\rlt_seed0_long6000.pt

.venv-rocm\Scripts\python.exe -m hangul_core.analyze_core_experiments
.venv-rocm\Scripts\python.exe -m pytest -q
```

## 8. 산출물

| 내용 | 경로 |
|---|---|
| 수 과제 지식 팩 | `knowledge/ko_number_v1.json` |
| 데이터 생성기 | `src/hangul_core/number_data.py` |
| 2000-step 원자료 | `results/hangul_core/e9_number/{gru,rlt}_seed{0,1,2}.json` |
| 6000-step RLT 원자료 | `results/hangul_core/e9_number_long6000/rlt_seed*_long6000.json` |
| probe 곡선 | `results/hangul_core/e9_number_long6000/probe_curves.json` |
| 통합 요약 | `results/hangul_core/summary.json` (`groups.e9_number`, `groups.e9_number_long6000`) |
| 테스트 | `tests/test_hangul_core_number.py` |

