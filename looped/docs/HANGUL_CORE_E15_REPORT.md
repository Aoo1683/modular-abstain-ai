# HANGUL-CORE E15: 지식 계층이 약해도 추론코어가 계산하는가 + 코어 확장

작성일: 2026-12-26 (KST), 새 목표 Round 14

## 0. 새 요구사항과 이번 라운드 위치

새 objective 문장이 추가됐다:

> “추론코어의 힘을 매우 강화시켜서 나머지 계층들의 정보가 약하더라도
> 자의적 추론을 통해 정보를 창발할 수 있게 만들것.”

이번 E15는 그 방향의 첫 두 실험이다.

1. **E15a core-only / weak knowledge:** 추론 시 지식 팩의 **전이표·검증기·
   교사 target·파서를 쓰지 않고** 시작 상태 id와 연산 id열만으로 계산했을 때
   어디까지 맞히는가?
2. **E15b core capacity scaling:** 가장 어려운 `bracket_depth`에서 GRU·RLT의
   폭을 약 3.85배 키우면 OOD가 좋아지는가?

## 1. E15a — core-only (지식 전이표·검증기·파서 미사용)

`src/hangul_core/core_only_eval.py`:

- benchmark 메타데이터에서 시작 상태·연산·(box 질의 위치)를 **상태/연산 id로
  대응시키기만** 하고, 코어에는 `start_state`, `op_ids`, `length`만 준다.
- `CoreSequence.state_after`에는 일부러 **모두 0인 dummy target**을 넣는다.
  `_predict_after`는 target을 읽지 않는다.
- 코어가 상태 id 시퀀스를 예측한 뒤에만 상태 이름으로 rendering하고 정답과
  비교한다. 지식 팩 전이표(`apply_sequence`)·검증기·확률 threshold는 계산
  경로에서 호출하지 않는다.
- 따라서 이 평가의 “약한 정보”는 **문장 파서 없이 들어온 시작/연산 심볼**이다.
  end-to-end 자연어 이해 결과가 아니라, 심볼만 들어올 때 코어가 의미를
  가중치 안에서 계산하는지를 보는 절제 실험이다.

### 결과 (OOD, seed0 체크포인트)

| 과제 | 코어 | OOD 예수 | core-only 궤적 전체 | core-only 답 |
|---|---|---:|---:|---:|
| color_rewrite | GRU / RLT | 192 each | **100% / 100%** | 100% / 100% |
| box_move | GRU / RLT | 192 each | **100% / 100%** | 100% / 100% |
| color_branch | GRU / RLT | 512 each | **100% / 100%** | 100% / 100% |
| number_mod10 | GRU / long-RLT | 640 each | **100% / 100%** | 100% / 100% |
| bracket_depth | GRU / RLT | 640 each | 93.91% / 72.50% | 94.22% / 76.41% |

이 수치는 기존 E1b/E2b/E7/E9/E12의 core 지표와 일치한다. 즉 **지식 전이표·
검증기 없이도** 이미 학습된 코어가 상태 궤적과 답을 계산한다. 남은 bracket
오류는 지식 계층 탓이 아니라 코어의 길이 외삽 한계다.

### 손상된 전이표에서도 코어는 원래 답을 계산한다

color 지식 팩의 모든 transition을 +1 mod 3으로 바꾼(표면 이름·연산 id는
그대로) 테이블을 사용해 core-only 평가를 하면:

- **core-only thought exact 100% (192/192)** — 원래 코어 예측은 변하지 않음.
- E4에서 같은 손상 테이블의 **검증기**는 원래 답을 **0/192 통과**시켰다.

이 대비는 “규칙 의미는 코어에, 표면 이름·전이표는 지식층에”라는 분리 구조를
행동으로 보여준다. 동시에 지식층이 **틀려서** 검증기가 거부해도 코어가
자기 계산을 유지한다는 뜻이지, 지식층 없이 새로운 규칙을 즉석 발명한다는
뜻은 아니다.

## 2. E15b — 코어 폭 3.85배 확장 (bracket_depth)

E12에서 유일하게 두 코어 모두 100%에 못 미쳤던 `bracket_depth`를 대상으로
**데이터·학습 스텝·시드·옵티마이저는 그대로 두고 코어 폭만 키웠다.**
2,000 steps×batch256, cosine schedule.

| 코어 | 기본 파라미터 | wide 파라미터 | wide 설정 |
|---|---:|---:|---|
| GRU | 87,962 | **339,738** (3.86×) | d_model64→128, hidden128→256 |
| RLT | 84,314 | **324,250** (3.85×) | d_model64→128, d_ff128→256 |

### 결과 (seed0·1, OOD 640예시)

| 코어 | 시드 | 기본 OOD 검증정답 | wide OOD 검증정답 |
|---|---:|---:|---:|
| GRU | 0 | 93.91% | **97.19%** |
| GRU | 1 | 96.72% | **98.75%** |
| RLT | 0 | 72.50% | **81.56%** |
| RLT | 1 | 70.63% | **91.25%** |

두 시드 평균:

- GRU 95.31% → **97.97%** (+2.66%p; ID 100%)
- RLT 71.56% → **86.41%** (+14.85%p; ID 100%)

### wide 2 seeds의 길이별 평균

| 길이 | wide GRU | wide RLT | 기본 GRU(3 seeds) | 기본 RLT(3 seeds) |
|---:|---:|---:|---:|---:|
| 9 | 100% | 98.4% | 99.2% | 95.8% |
| 10 | 100% | 97.3% | 99.7% | 90.6% |
| 12 | 99.2% | 92.2% | 98.7% | 79.7% |
| 16 | 98.0% | 78.1% | 95.1% | 57.0% |
| 24 | **92.6%** | **66.0%** | 84.1% | 39.6% |

**해석:** 같은 지식 팩·같은 데이터·같은 예산에서 코어 파라미터를 3.85배 키우는
것만으로 seed0·1 모두 OOD가 개선됐다. 특히 RLT의 상승폭이 컸고, 길이24 OOD
검증정답은 기본 3-seed 평균 39.6% → wide 2-seed 평균 66.0%로 올랐다.
“추론코어를 강화하면 약한 지식 계층을 더 보완할 수 있다”는 방향의 긍정적
초기 증거다.

### 그러나 아직 부족하다

- wide GRU도 97.97%로 100%가 아니며 최대 길이24가 92.6%다.
- wide RLT는 86.41%이고 seed 편차가 크다(81.56 vs 91.25).
- 이 실험은 **seed0·1 두 개뿐**이다(기본 E12는 3 seeds). wide seed2 미실행.
- 모델 폭만 키웠으며 깊이·위치 인식·커리큘럼·정규화·beam/검증기 재정렬과의
  결합은 하지 않았다. 모델이 “매우 강해졌다”보다 **한 방향의 확장이 효과
  있었다**가 정확한 결론이다.

## 3. 새 objective 관점의 정리

- **달성한 것:** core-only 조건에서 5과제 중 4과제가 seed0에서 100%;
  bracket도 기본 GRU 93.9% 그대로. 전이표를 망가뜨려도 core-only 100% 유지.
  wide 코어는 bracket OOD를 두 시드에서 일관되게 크게 올림.
- **아직 아닌 것:** 추론코어가 **없는 정보를 새로 추론해 창발**하는 단계
  (예: 일부 transition 없이 예시에서 규칙 귀납, 모순된 지식 중 선택, 잡음 있는
  파서 심볼 복구)는 아직 실험하지 않았다. 현재 E15는 “학습된 의미를 지식
  표·검증기 없이도 재현한다” 수준이다.
- **다음 핵심 질문:** 지식 테이블 일부를 제거하거나 잘못된 후보 여러 개를
  주었을 때, 코어가 제약·자기 일관성·경험으로 정답 규칙을 골라낼 수 있는가?
- “자의적 추론”은 **검증되지 않은 상상으로 사실을 만들어내는 것**이 아니라,
  약한 증거로부터 논리적 제약·불확실성·자기 검증으로 정보를 채우는 능력으로
  다루겠다. 근거 없는 확신은 강한 추론이 아니라 환각이다.

## 4. 한계

- core-only는 benchmark 메타데이터의 시작/연산 id를 사용했다. 자연어 prompt
  parser를 거치지 않은 절제이며, 실제 end-to-end로 “약한 정보”만 받는
  시스템이 아니다.
- 손상된 전이표 실험은 color E1b GRU seed0·OOD 192예시만.
- wide 결과는 bracket·seed0·1·2,000 steps만. 다른 과제로의 전이·동등한
  파라미터 수의 다른 구조 비교·더 큰 폭/깊이 탐색은 아직이다.
- wide GRU 학습은 CPU에서 각 시드 약 7.8–8분이었다(같은 시각 다른 wide RLT와
  병행 실행으로 실제 벽시계는 달라질 수 있음). 성능/비용 결론은 아니다.
- wide 코어도 완전히 해결하지 못했다. 지식 계층을 완전히 배제하면 파서 없는
  종단간 사용자 입력을 처리할 수 없다.

## 5. 다음 라운드

1. **불확실한/모순된 지식에서 추론:** 후보 전이 여러 개, 일부 누락 마스크,
   잘못된 지식과 올바른 지식을 섞어 코어가 자기 일관성으로 맞는 경로를 고르는
   지식-약화 벤치마크.
2. **규칙 귀납:** 몇 개의 예시(상태→다음 상태)만 주고 새로운 규칙을 추론해
   적용하는 in-context / meta-learning 과제.
3. wide seed2·더 큰 폭/깊이·길이 커리큘럼으로 bracket 100% 도전.
4. E6 빔 재정렬을 wide/number/bracket RLT에 적용하고 **검증기 없는
   self-consistency**와 비교 — 어느 쪽이 “코어 자체 추론 강화”에 가까운가.

## 6. 재현 명령

```powershell
cd C:\looped

.venv-rocm\Scripts\python.exe -m hangul_core.core_only_eval

# wide GRU seed0 (seed1는 --seed 1)
.venv-rocm\Scripts\python.exe -m hangul_core.train_color_core `
  --task bracket --knowledge knowledge\ko_bracket_v1.json `
  --core gru --steps 2000 --batch-size 256 --lr 1e-3 --weight-decay 0.01 `
  --warmup-frac 0.05 --seed 0 --eval-every 250 --log-every 400 `
  --eval-batch-size 256 --threads 1 --device cpu `
  --d-model 128 --hidden-size 256 --num-layers 1 `
  --out results\hangul_core\e15_core_wide\gru_seed0.json `
  --save-model results\hangul_core\e15_core_wide\gru_seed0.pt

# wide RLT seed0: --core rlt --device cuda --d-model 128 --n-heads 4 --d-ff 256

.venv-rocm\Scripts\python.exe -m hangul_core.analyze_core_experiments
.venv-rocm\Scripts\python.exe -m pytest -q
```

## 7. 산출물

| 내용 | 경로 |
|---|---|
| core-only 평가 코드·결과 | `src/hangul_core/core_only_eval.py`, `results/hangul_core/e15_core_only/summary.json` |
| wide 코어 2 seeds | `results/hangul_core/e15_core_wide/{gru,rlt}_seed{0,1}.json/.pt` |
| wide 집계 | `results/hangul_core/summary.json`의 `groups.e15_core_wide` |
| 기존 E12 기준선 | `docs/HANGUL_CORE_E12_REPORT.md` |
