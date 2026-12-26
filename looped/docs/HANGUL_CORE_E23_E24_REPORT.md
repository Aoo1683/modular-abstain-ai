# HANGUL-CORE E23·E24: 5상태 순열 귀납 확장 + 한국어 표면 연결

작성일: 2026-12-26 (KST), 새 목표 Round 22

## 0. 한 줄 결과

E22의 4상태 in-context 순열 귀납을 **5상태(5!=120개 순열)**로 키우고,
한국어 상태 이름·예시·질문·생각/답 템플릿으로 감쌌다.

- 120개 순열 중 **96개만 학습**, **24개 held-out**
- 3 seeds 모두 held-out 14,400예시 **100%** (예시에 없는 질문의 소거 추론 포함)
- 한국어 prompt 파서가 14,400예시에서 토큰을 **왕복 손실 없이** 복원
- 한국어 prompt→코어→`<생각>…</생각><답>…</답>` end-to-end도 **3 seeds 100%**
- 예시만 사용하는 국소 일관성 검사도 100% 통과

## 1. E23 — n=5 미학습 순열 귀납

### 과제

- 상태 0..4, 순열 120개 중 train 96 / test 24 (seed 20261226로 분리)
- 각 순열마다:
  - 입력 4개(5개 중 하나 생략) 예시 + 질문 5개 + 예시 순서 4!=24
  - 5×5×24 = 600 에피소드/순열
  - train **57,600**, test **14,400**
- 시퀀스 길이 9: `[x1,f(x1),x2,f(x2),x3,f(x3),x4,f(x4),query]`
  (역할별 토큰: 입력0–4, 출력5–9, 질문10–14)
- test 질문의 75%는 예시 입력, 25%는 예시에 없는 입력(5개 중 남은 하나).
  후자는 전단사 소거 추론을 요구.

### 모델·학습

- E22와 같은 `InContextPermutationCore`, `n_states=5`, `max_pos=9`
- **68,805 파라미터**, Transformer2층 d_model64 heads4 FFN128
- 1,500 steps × batch128, Adam lr1e-3, seeds0·1·2, CPU
- train/test 토큰 시퀀스가 정확히 겹치지 않음을 검증

### 결과

| seed | train accuracy | held-out 순열 test | 예시에 있던 질문 | 예시에 없던 질문 |
|---:|---:|---:|---:|---:|
| 0 | 100% | 100% | 100% | 100% |
| 1 | 100% | 100% | 100% | 100% |
| 2 | 100% | 100% | 100% | 100% |

우연 수준 20%, test 14,400예시/seed. 5상태에서도 4상태의 결과가 유지됐다.
E23은 E22의 4상태 결과를 상위 상태 수에서 재현한 것이지 새로운 방법론은 아니다.

## 2. E24 — 한국어 표면 연결

`src/hangul_core/korean_permutation_induction.py`:

- 한국어 상태 이름 5개: `빨강, 파랑, 노랑, 초록, 보라`
- 고정 한국어 템플릿:

```text
규칙을 예시로 알려줄게.
예시: 파랑→초록, 노랑→파랑, 초록→노랑, 보라→빨강
질문: 빨강 다음은?
```

- `parse_korean_prompt`가 예시 쌍과 질문을 토큰 시퀀스로 복원.
  14,400 test 에피소드 토큰-프롬프트 왕복이 모두 일치.
- `KoreanPermutationInductionSystem.answer`:
  - 토큰→모델→정답 상태 id→한국어 상태 이름.
  - `<생각>예시 네 쌍으로 미루어 질문 상태 빨강의 다음 상태는 보라입니다.</생각><답>보라</답>
    형식으로 출력.
  - **국소 일관성 검사**: 보여준 예시에 이미 같은 질문 입력이 있으면 그 출력과
    일치해야 하고, 질문 입력이 예시에 없으면 출력이 예시 출력들에 쓰이지
    않았어야 한다. 이는 지식 근거이며 완전한 외부 검증기는 아니다.
- 결과: seed0·1·2 모두 **한국어 end-to-end 100%** (14,400예시), 국소 일관성 100%.

실제 샘플:

```text
질문: 빨강 다음은?
답: 보라
생각: 예시 네 쌍으로 미루어 질문 상태 빨강의 다음 상태는 보라입니다.
```

## 3. 해석과 새 objective

- E16은 학습한 5개 연산 중 선택, E22는 4상태 미학습 순열 귀납.
  E23·E24는 이 능력을 **더 큰 함수 공간(120순열)**과 **한국어 표면**으로 확장.
- “한국어로 생각하고 답하는” 형태를 갖췄지만, 생각 문장은 **템플릿**이지
  학습된 설명이 아니다. 실제 추론은 토큰 Transformer 안에서 일어난다.
- 강한 코어가 예시 4쌍에서 숨은 순열을 추론하고, 질문이 예시에 없는 경우에도
  쓰이지 않은 출력을 소거해 정답을 창발한다.

## 4. 한계

- n=5·4 demo·query 임의(75% seen,25% unseen)라는 특수 구조. 6상태 이상은 미시험.
- **전단사 순열 가정**: 모든 f가 순열이고, 예시 4개가 5개 중 4개 입력을
  제공한다. 비순열·함수족 혼합·불완전 예시는 미검증.
- 한국어 표면은 **고정 템플릿 1종**이며 자유로운 표현·오타·말투 변형은 없다.
- `한국어 end-to-end 100%`는 같은 고정 템플릿 14,400 test로 측정했다.
  다른 스타일의 한국어 prompt로의 일반화를 뜻하지 않는다.
- 국소 일관성 검사는 예시만 사용하는 필요조건 검사다. 숨은 규칙의 모든
  전이를 완전하게 검증하지 않으며, 모델이 국소 조건을 만족하는 오답을 낼
  가능성은 있다(현 test에서는 없었다).
- E18 증거 게이트·모호성·노이즈·unknown 함수 거절과 결합하지 않았다.
  E24 시스템은 대화 매니저·CLI에 아직 연결되지 않았다.
- 3 seeds 모두 100%지만 seeding 및 하이퍼파라미터 탐색은 제한적이다.

## 5. 다음 라운드

1. 6상태 이상에서의 일반화(표본 효율·에피소드 수 제한)와 비순열 함수족.
2. **한국어 표면 변형**(다른 문장틀·어순) 및 노이즈·모호 예시에서 증거 게이트.
3. n=5 귀납 코어를 기존 파이프라인·대화 매니저·CLI에 연결.
4. 순열 귀납 모델의 설명 생성(critic/설명 평가).

## 6. 재현 명령

```powershell
cd C:\looped

.venv-rocm\Scripts\python.exe -m hangul_core.train_permutation_induction `
  --n-states 5 --train-count 96 --steps 1500 --batch-size 128 --lr 1e-3 --threads 1 `
  --out-dir results\hangul_core\e23_permutation_induction_n5

.venv-rocm\Scripts\python.exe -m hangul_core.e24_korean_permutation_eval
.venv-rocm\Scripts\python.exe -m pytest -q
```

## 7. 산출물

| 내용 | 경로 |
|---|---|
| E23 5상태 학습·체크포인트 | `results/hangul_core/e23_permutation_induction_n5/seed{0,1,2}.pt`, `summary.json` |
| 한국어 표면 wrapper | `src/hangul_core/korean_permutation_induction.py` |
| E24 한국어 평가 | `src/hangul_core/e24_korean_permutation_eval.py`, `results/hangul_core/e24_korean_permutation/summary.json` |
| 테스트 | `tests/test_hangul_core_korean_permutation_induction.py` (전체 93 passed) |
