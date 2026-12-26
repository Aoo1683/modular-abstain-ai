# HANGUL-CORE E3·E4: 과정 감독의 인과 기여와 한국어 표면 교체

작성일: 2026-12-26 (KST), 새 목표 Round 3

## 0. 한 줄 결과

- **E3 (과정 감독 절제):** 같은 E1b 조건(1500×64, train 351, 같은 지식·파서·
  실현·검증·코어)에서 손실 마스크만 **최종 상태만 감독**으로 바꾸자 두 코어의
  OOD 검증정답이 100%→**0%**로 붕괴했고, OOD 답 정확도도 우연 수준(33.3%)으로
  떨어졌다. 과정 전체의 단계별 상태 감독이 이 모듈형 해법의 핵심 기여다.
- **E4 (지식 표면 교체):** 같은 코어 가중치를 둔 채 한국어 상태·물건 이름과
  생각/답 템플릿을 바꾼 지식 팩으로 12개(색 6·box 6) OOD 재평가한 결과 모두
  **검증정답 100%**를 유지했다. 반면 **규칙 의미(전이표)만 바꾸고 재학습하지
  않은 음성 통제**에서는 검증정답이 **0/192(0%)**였다. 즉 표면 지식은 자유롭게
  교체되지만, 학습된 의미 전이는 코어 가중치에 실제로 들어 있다.

## 1. E3: 최종 상태만 감독하면 OOD가 사라진다

### 1.1 설계

- 과제·데이터: `color_rewrite`, E1b와 동일하게 기존 train 351개를 심볼열로
  사용, 1500 steps × batch 64 = 96k 샘플, seeds 0·1·2.
- 동일: 지식 팩·한국어 파서·KoreanTraceRealizer·KoreanTraceVerifier·
  `GRUStateCore`/`RLTStateCore`·초기화·옵티마이저·평가 351 ID/192 OOD.
- **유일한 변경:** 학습 손실.
  - `full`(E1b 기존): 각 연산 직후 상태를 모두 cross-entropy 감독.
  - `final`(E3): 각 시퀀스 길이 L의 **마지막 상태만** cross-entropy 감독.
    마스크 이외의 로짓·모델·입력은 같다(단위 테스트
    `test_process_supervision_modes_change_only_the_training_mask`).
- E3 출력: `results/hangul_core/e3_supervision/{gru,rlt}_final_seed{0,1,2}.json`.
  비교 기준 full은 `results/hangul_core/e1b_matched/{gru,rlt}_seed{0,1,2}.json`.

### 1.2 결과 (3 seeds 평균 ± SD)

| 코어 | 감독 | ID 검증정답 | ID 답 정확도 | OOD 답 정확도 | OOD 생각 전체 | OOD 검증정답 | OOD 상태토큰 |
|---|---|---:|---:|---:|---:|---:|---:|
| GRU | full (E1b) | 100% | 100% | 100% | 100% | **100%** | 100% |
| GRU | **final-only** | 27.35 ± 1.59% | 49.19 ± 2.16% | 33.85 ± 1.88% | **0%** | **0%** | 50.26 ± 0.77% |
| RLT | full (E1b) | 100% | 100% | 100% | 100% | **100%** | 100% |
| RLT | **final-only** | 20.13 ± 1.62% | 43.49 ± 0.72% | 32.64 ± 2.67% | **0%** | **0%** | 46.73 ± 0.76% |

OOD 우연 수준은 33.3%다. final-only인 두 코어의 OOD 답 정확도
33.85%/32.64%는 우연과 구별되지 않는다. seed별 OOD 답:

- GRU final-only: seed 0 35.42%, seed 1 31.77%, seed 2 34.38%.
- RLT final-only: seed 0 34.90%, seed 1 29.69%, seed 2 33.33%.

OOD thoughts 전체일치·검증정답은 6개 실행 모두 정확히 0%다.

### 1.3 해석

- **단일 변수 절제의 강한 증거:** 파서·지식·실현·코어·예산을 전부 고정하고
  손실 마스크만 바꿨다. full은 OOD 100%, final-only는 0%. 이 과제·예산·코어
  구조에서는 **과정 감독이 OOD의 필요조건**이다.
- final-only도 학습 배치의 마지막 상태 손실은 0까지 내려갔다. 그러나 held-out
  ID 답 정확도는 43~49%, OOD는 우연 수준이었다. 351개 학습 열의 마지막 답을
  암기하는 표면 해에 빠지고, 상태를 조합하는 알고리즘으로 일반화하지 못했다.
- “중간 생각은 어차피 출력해야 하니 참고만 한 것”이 아니라, **추론코어가
  매 단계 상태를 올바르게 표현하도록 밀어주는 감독이 상태 공간을 정렬하고
  길이 외삽을 가능하게 한 핵심 조건**이었다.
- 한계: 이 결론은 이 합성 과제·1500×64·세 seeds·두 코어 범위다. 더 많은 데이터,
  더 긴 학습, 다른 보조 손실/스타디움에서는 final-only도 가능할 수 있다.
  그것을 “불가능”이라고 주장하지 않는다.

## 2. E4: 지식 표면 교체와 의미 교체 음성 통제

### 2.1 설계

- 사용한 체크포인트: E1b color-matched 3 seeds × 2 코어 = 6개; E2b box-matched
  3 seeds × 2 코어 = 6개. 가중치는 **일절 수정·재학습하지 않았다.**
- 새 지식 팩 (E1/E2와 같은 state/operation **id**, transition id는 그대로):
  - color: 상태 이름 `빨강/파랑/노랑 → 다홍/쪽빛/금색`,
    규칙 표면형의 색 이름도 교체. 생각/답 태그
    `<생각>…</생각><답>…</답>` → `<사고>…</사고><최종답>…</최종답>`,
    화살표 `→ → ⇒`.
  - box: 물건 `사과/공/열쇠 → 복숭아/주사위/자물쇠`; 같은 새 태그·화살표.
- 평가: E1/E2와 동일한 OOD 192 예시의 프롬프트·gold 상태 문자열을 같은
  이름 교체 규칙으로 바꾼 뒤, 원래와 같은 체크포인트와 새 지식 팩으로
  `evaluate_color_system`/`evaluate_box_system` 실행.
- 출력: `results/hangul_core/e4_surface_swap/summary.json`,
  `ko_color_surface_swap.json`, `ko_box_surface_swap.json`.

### 2.2 결과

| 과제 | 체크포인트 | 표면 교체 후 OOD 검증정답 | OOD 답 정확도 | OOD 생각 전체 |
|---|---|---:|---:|---:|
| color | E1b GRU 3 seeds | **100% (3/3)** | 100% | 100% |
| color | E1b RLT 3 seeds | **100% (3/3)** | 100% | 100% |
| box | E2b GRU 3 seeds | **100% (3/3)** | 100% | 100% |
| box | E2b RLT 3 seeds | **100% (3/3)** | 100% | 100% |

상태 이름과 thought/answer 템플릿이 바뀌었는데도 12개 체크포인트 전부가
새 프롬프트를 grounding하고 새 한국어 표면을 올바르게 실현·검증했다.
코어 입장에서는 정수 id가 그대로이고, 파서·실현기·검증기가 외부 지식 팩을
따라 바뀌었기 때문이다.

예: 같은 색 코어에 `시작: 다홍 / 규칙: 다음 색`을 넣으면
`<사고>다홍⇒쪽빛</사고><최종답>쪽빛</최종답>`을 낸다.

### 2.3 음성 통제: 의미 전이를 바꾸면 실패해야 정상

color 지식 팩의 **모든 연산 transition을 +1 mod 3**으로 바꾸고(표면 이름·별칭·
프롬프트·코어 가중치는 그대로) E1b GRU seed0으로 같은 OOD 192개를 검증했다.
결과는 **검증정답 0/192 (0%)**였다.

이 통제는 두 가지를 보인다.

1. 추론코어는 추론 시 지식 팩의 전이표를 조회해 정답을 내는 것이 아니다.
   전이표를 바꾸자 코어의 예측이 새 규칙과 맞지 않게 됐다.
2. 검증기는 코어와 독립적으로 새 지식 규칙을 적용해 불일치를 잡아냈다.
   규칙 의미를 바꾸면 코어를 다시 학습해야 한다. **재학습 없이 자유롭게
   바꿀 수 있는 것은 표면 이름·템플릿·별칭이지 과제 의미가 아니다.**

## 3. 종합 해석과 다음 질문

현재까지의 증거를 인과적으로 읽으면:

- E1b vs 이전 end-to-end RLT-LM: end-to-end OOD 0% → 심볼 상태코어 100%.
  단, 파서 분리·심볼 head·과정 감독·데이터 분포 등 여러 변화가 함께 있었다.
- **E3:** 그중에서도 **단계별 상태 감독**은 단일 변수로 OOD의 필요조건임을
  보였다(같은 조건에서 full 100% vs final-only 0%).
- **E4:** **한국어 표면 지식(이름·템플릿)은 코어와 분리**되어 재학습 없이
  교체 가능하며, **의미 전이는 코어에 학습**되어 있고 검증기가 그 둘을
  독립적으로 다룬다.
- 아직 남은 병목 질문: “한국어 **자연문을 읽는 일** 자체도 학습 모듈로
  대체할 수 있는가?”, “상태 head의 이득과 파서 분리의 이득은 각각 얼마인가?”,
  “더 다양한 과제·더 긴 길이에서도 과정 감독이 필요조건인가?”.

다음 라운드 후보:

1. 공통 `TaskAdapter`로 color/box를 통합하고, 새 지식 팩·어댑터만으로 세 번째
   과제(간단한 산술/조건 분기)를 추가.
2. **학습 한국어 표면 파서**: 고정 별칭 정규식 대신 문자/자모 특징 기반
   한국어 문장 분류기를 별도 학습해 같은 코어에 연결하고, 자연문 변형
   stress set에서 정확도를 측정. 파서가 틀린 경우 오류를 명확히 분리.
3. **병목 분해의 남은 축:** raw Korean를 입력으로 받는 조건부 상태 모델 vs
   심볼 파서+코어를 같은 데이터·예산으로 비교(파서/head 기여 분리).
4. **검증기 기반 후보 재정렬:** 코어의 top-k 상태 경로를 독립 검증기로 거르는
   inference-time layer가 RLT E1/E2의 잔여 오류를 회복하는지.
5. **기억 계층:** 작업기억/에피소드기억을 실제 추론 경로에 연결.

## 4. 재현 명령

```powershell
cd C:\looped

# E3 final-only supervision, RLT seed0 (GRU는 --core gru --threads 1 --device cpu)
.venv-rocm\Scripts\python.exe -m hangul_core.train_color_core `
  --core rlt --steps 1500 --batch-size 64 --train-source benchmark `
  --train-per-length 48 --eval-per-answer 16 --supervision final `
  --seed 0 --eval-every 250 --log-every 300 --eval-batch-size 256 `
  --device cuda --out results\hangul_core\e3_supervision\rlt_final_seed0.json `
  --save-model results\hangul_core\e3_supervision\rlt_final_seed0.pt

# E4 표면 교체 + 의미 교체 음성 통제
.venv-rocm\Scripts\python.exe -m hangul_core.e4_surface_swap

# 집계 (E3 포함)
.venv-rocm\Scripts\python.exe -m hangul_core.analyze_core_experiments
.venv-rocm\Scripts\python.exe -m pytest -q
```

## 5. 산출물

| 내용 | 경로 |
|---|---|
| E3 원자료 | `results/hangul_core/e3_supervision/{gru,rlt}_final_seed{0,1,2}.json` |
| E3 집계 | `results/hangul_core/summary.json`의 `groups.e3_supervision` |
| E4 요약 | `results/hangul_core/e4_surface_swap/summary.json` |
| E4 교체 지식 팩 | `results/hangul_core/e4_surface_swap/ko_color_surface_swap.json`, `ko_box_surface_swap.json` |
| E4 코드 | `src/hangul_core/e4_surface_swap.py` |
| 감독 옵션 코드 | `src/hangul_core/train_color_core.py --supervision full|final` |
| 테스트 | `tests/test_hangul_core.py` (과정 감독 마스크 포함, 전체 52 passed) |
