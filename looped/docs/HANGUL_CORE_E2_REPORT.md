# HANGUL-CORE E2: 두 번째 한국어 과제 `box_move`로 모듈 계약 확장

작성일: 2026-12-26 (KST), 새 목표 Round 2

## 0. 한 줄 결과

색 상태 과제에서 만든 **같은 GRU/RLT 상태코어 클래스**를 코드 아키텍처 변경 없이
새 한국어 지식 팩 `knowledge/ko_box_v1.json`(상태 6개·규칙 5개·질의 위치 3개)에
연결했다. ID 384예시와 OOD 192예시(길이 9·10·12·16)에서:

- **GRU 상태코어**: 3 seeds 모두 ID·OOD **검증정답 100%**.
- **RLT 상태코어**: 3 seeds 평균 OOD **검증정답 97.22 ± 3.94%**, 질의물건 답
  정확도 98.96%, 상태토큰 정확도 99.51%; ID는 100%.
- 예산 통제 E2b(1500×64, 기존 train 384예시)에서는 두 코어 모두 **ID·OOD 100%**.
- 한국어 자연문 prompt와 축약형 prompt 모두 같은 체크포인트로 같은 성적.

따라서 최소한 이 작은 상태추적 과제군에서는 **추론코어와 지식/표면 모듈의 분리
계약이 두 번째 과제로 이식 가능**함을 보였다. 여전히 사람이 작성한 한국어
지식 팩과 파서를 쓰는 합성 파일럿이며, 범용 한국어 모델은 아니다.

## 1. `box_move` 한국어 지식 팩

기존 벤치마크 의미(`ecore_lite.korean_task.apply_box_rule`)를 새 지식 팩으로
옮겼다.

- 상태: `사과,공,열쇠` 같은 세 자리(왼쪽·가운데·오른쪽) 순서 6종.
- 연산: 모두 왼쪽으로 한 칸 밀기, 모두 오른쪽으로 한 칸 밀기, 사과↔공,
  공↔열쇠, 사과↔열쇠 5종. 6개 상태에 대한 permutation으로 검증.
- 질의: 왼쪽·가운데·오른쪽 중 하나. 생각에는 매 연산 후 **전체 세 자리 상태**를
  한국어로 쓰고, 답은 질의한 자리의 물건이다.
- 자연문 예: `처음에는 왼쪽에 열쇠, 가운데에 사과, 오른쪽에 공이 있어. …`
- 축약문 예:

```text
시작: 공,사과,열쇠
왼쪽→오른쪽 순서
규칙: 사과↔열쇠, 왼쪽밀기, 공↔열쇠, … , 왼쪽밀기
묻기: 오른쪽
```

새 과제 모듈:

- `knowledge/ko_box_v1.json` — 상태 이름 6종(쉼표 구분), 연산 별칭(자연문/축약문),
  transition 5×6, 질의 위치·물건 목록, thought/answer 템플릿.
- `src/hangul_core/box_task.py` — `BoxKnowledgePack`, `parse_box_prompt`,
  `BoxTraceRealizer`, `BoxTraceVerifier`, `BoxCoreSystem`.
- `src/hangul_core/box_data.py` — `box_move` train/ID/OOD 어댑터, symbolic batch,
  시스템 평가.
- `src/hangul_core/train_box_core.py` — 같은 `GRUStateCore`/`RLTStateCore`에
  symbol-only 입력으로 학습.

**지식/벤치마크 일치 검증:** 384 train + 384 ID + 192 OOD 전 예시에서 지식 팩이
만든 시작 상태·연산열·전체 상태 궤적·질의 위치·최종 답이 원 벤치마크와
정확히 같은지 assert한다. 새 지식 팩의 5개 연산×6개 상태 전이 전부를
`apply_box_rule`과 교차 검증하는 테스트도 있다.

## 2. 프로토콜

- 공통 코어: `GRUStateCore(n_states=6, n_operations=5, d_model=64, hidden=128)`
  84,294 파라미터; `RLTStateCore(n_states=6, n_operations=5, d_model=64,
  d_ff=128, n_heads=4, max_pos=32, init_scale=0.5)` 81,926 파라미터.
  둘 다 한국어 문자열이나 정답 전이표를 입력으로 받지 않고 정수 시작 상태·연산
  id열만 받는다. **E1의 코어 클래스 자체를 변경하지 않았다.**
- E2 main: 길이 1..8 무작위 합성, 2000 steps × batch 256, seeds 0·1·2.
- E2b matched: 기존 train 384예시(길이별 48)를 심볼열로 변환,
  **1500 steps × batch 64 = 96k** 샘플, seeds 0·1·2.
- 최적화: AdamW lr 1e-3, betas .9/.95, wd .01, warmup 5%+cosine, clip 1.0.
- 평가: 기존 `build_pilot_dataset(benchmarks=('box_move',))`의 train/ID/OOD를
  그대로 사용, compact·natural 각각. OOD는 길이 9·10·12·16 각 48.
- GRU는 ROCm MIOpen GRU 커널 컴파일 문제 때문에 CPU threads=1, RLT는 GPU.
  이 실행환경의 속도 차이를 성능 비교로 해석하지 않는다.

지표 정의:

- `verified_rate`: 완성된 한국어 `<생각>…</생각><답>…</답>`의 **모든 상태 전이와
  질의물건 답**이 지식 규칙과 일치.
- `answer_accuracy`: 질의한 자리의 물건이 gold와 일치.
- `thought_exact_accuracy`: 시작 포함 전체 배치(상태) 궤적이 gold와 일치.
- `state_token_accuracy`: 전체 상태 위치별 정확도.

## 3. 결과 (3 seeds 평균 ± 표본SD)

| 실행 | 코어 | 파라미터 | ID 검증정답 | OOD 답 정확도(질의물건) | OOD 생각 전체일치 | **OOD 검증정답** | OOD 상태토큰 |
|---|---|---:|---:|---:|---:|---:|---:|
| E2 main | GRU | 84,294 | 100% | 100% | 100% | **100.0%** | 100% |
| E2 main | RLT | 81,926 | 100% | 98.96 ± 1.38% | 97.22 ± 3.94% | **97.22 ± 3.94%** | 99.51% |
| E2b matched | GRU | 84,294 | 100% | 100% | 100% | **100.0%** | 100% |
| E2b matched | RLT | 81,926 | 100% | 100% | 100% | **100.0%** | 100% |

### 3.1 seed별 E2 main OOD

| 코어 | seed 0 | seed 1 | seed 2 |
|---|---:|---:|---:|
| GRU — 검증정답 / 질의답 / 생각 | 100 / 100 / 100% | 100 / 100 / 100% | 100 / 100 / 100% |
| RLT — 검증정답 | 100% | 98.96% | 92.71% |
| RLT — 질의 물건 답 | 100% | 99.48% | 97.40% |
| RLT — 생각 전체일치 | 100% | 98.96% | 92.71% |

RLT seed 2는 생각 궤적 하나가 길이 16 근처에서 틀려도 질의한 자리의 물건은 맞는
경우가 있어 질의답 정확도(97.40%)가 생각 전체일치(92.71%)보다 높다. 또한
GRU/E2b처럼 완전 성공한 실행도 나왔다.

### 3.2 길이별 E2 main RLT

| 길이 | n/seed | 질의답 정확도 | 검증정답 | 상태토큰 정확도 |
|---:|---:|---:|---:|---:|
| 9 | 48 | 100% | 100% | 100% |
| 10 | 48 | 100% | 100% | 100% |
| 12 | 48 | 100% | 98.61% | 99.77% |
| 16 | 48 | 95.83% | 90.28% | 98.44% |

E2 main GRU와 E2b GRU/RLT는 모든 길이에서 100%였다. 자연문 prompt에서도
compact와 같은 OOD 검증정답이었다(RLT 97.22%, GRU 100%).

### 3.3 성공 생성 예 (E2 main RLT seed 0, OOD 길이 9)

```text
시작: 공,사과,열쇠
왼쪽→오른쪽 순서
규칙: 사과↔열쇠, 왼쪽밀기, 공↔열쇠, 왼쪽밀기, 왼쪽밀기, 오른쪽밀기, 사과↔공, 사과↔열쇠, 왼쪽밀기
묻기: 오른쪽

<생각>공,사과,열쇠→공,열쇠,사과→열쇠,사과,공→공,사과,열쇠→사과,열쇠,공→
열쇠,공,사과→사과,열쇠,공→공,열쇠,사과→공,사과,열쇠→사과,열쇠,공</생각>
<답>공</답>
```

gold 전체 상태 궤적과 질의물건 답이 일치한다.

## 4. E1과 합친 해석

| 과제 | 코어 | E main OOD 검증정답 | E matched OOD 검증정답 |
|---|---|---:|---:|
| `color_rewrite` (E1) | GRU | 100% | 100% |
| `color_rewrite` (E1) | RLT | 94.27 ± 5.13% | 100% |
| `box_move` (E2) | GRU | 100% | 100% |
| `box_move` (E2) | RLT | 97.22 ± 3.94% | 100% |

두 과제 모두에서 **같은 상태코어 구조**가 높은 OOD를 냈다. 과제가 바뀔 때
바뀐 것은 상태 수(3→6)·연산 수(5→5)·지식 팩·파서·실현기·검증기뿐이고
추론코어 계약은 그대로다. 이는 “한 모델이 언어와 지식을 모두 암기”하는 대신
**지식·표면은 외부 모듈, 상태 전이는 작은 신경코어**로 나누는 설계가 적어도
이 두 합성 과제에서 작동함을 보여준다.

주의: `box_move`는 기존 end-to-end 한국어 파일럿을 돌린 적이 없으므로 E1처럼
“이전 0% → 새 100%”의 비교 기준선이 없다. E2는 **새 과제 이식성** 증거다.

## 5. 한계·반증 관점

- 여전히 사람이 만든 지식 팩·정규식 파서·템플릿 실현기다. 신경코어는 한국어를
  읽지 않습니다(입력은 정수 심볼). “한국어로 생각”은 생성된 한국어 사고 표면이
  한국어 템플릿·상태 이름으로 구성된다는 공학적 의미다.
- 두 과제 모두 작은 합성 상태공간(3색, 6 배치)과 짧은 길이≤16. 긴 문단·산술·
  다중 객체/다단계 과제로 일반화되지 않았다.
- `box_move`는 답만 질의 위치 물건이고 thought에는 전체 상태를 노출하므로,
  "생각 과정이 맞았는가"와 "우연히 답만 맞았는가"를 분리했다. RLT seed 2처럼
  thought 전체일치 < 질의답 정확도인 경우가 그 예다.
- 3 seeds·단일 데이터 seed·두 과제. 100%는 천장 효과가 있어 모델/방법 간
  우열을 가리기 어렵다. E1 main과 E2 main은 합성 데이터 512k 샘플,
  matched는 96k 샘플로 서로 다른 예산을 함께 보고한다.
- **한계 있는 모듈화:** 코어는 공유하지만 파서·실현기·검증기는 과제별 코드다.
  공통 `TaskAdapter` 플러그인 인터페이스로 통합 리팩터링하는 것은 다음 라운드
  과제다. 지금 상태로 새 과제를 추가하려면 새 지식 팩과 (유사한) 어댑터 코드가
  필요하다.
- E2의 100%는 새 지식 규칙을 학습한 것도, 한국어 어순·조사를 이해한 것도
  아니다. 지식 팩이 상태·연산 의미를 제공하고 코어가 그 위의 전이 합성만
  학습한다.

## 6. 다음 라운드

1. **공통 TaskAdapter 계약**으로 `color_rewrite`와 `box_move`를 하나의 지식 팩
   로더/평가 루프로 통합한다. 새 과제가 코드 수정 없이 JSON 추가만으로 되는지
   목표.
2. **병목 분해 실험:** 같은 E1b에서 (a) 자연어 완성 LM head vs 심볼 상태 head,
   (b) thought 전체 감독 vs 최종답만 감독, (c) 과정별/문장별 토크나이저를
   통제해 OOD 이득의 원천을 분리한다.
3. **지식 계층 확장:** `box_move` 지식 팩을 변형한 counterfactual(다른 초기
   배치·다른 질의 규칙·다른 회전 방향)을 같은 코어로 재학습 없이 평가해
   knowledge swap/modularity를 검증.
4. **기억 계층·검증기 재정렬:** 후보 상태경로 여러 개를 검증기로 거르는
   inference-time search와 작업기억을 분리해 추가.
5. **학습 한국어 파서·형태론:** 고정 별칭 목록 바깥의 자연문 변형을 지식층이
   놓치지 않도록 한국어 형태/자모 특징을 학습하는 별도 모듈 시험.

## 7. 재현 명령

```powershell
cd C:\looped

# E2 main, RLT box_move seed 0 (GRU: --core gru --threads 1 --device cpu)
.venv-rocm\Scripts\python.exe -m hangul_core.train_box_core `
  --core rlt --steps 2000 --batch-size 256 --lr 1e-3 --weight-decay 0.01 `
  --warmup-frac 0.05 --seed 0 --eval-every 250 --log-every 400 `
  --eval-batch-size 256 --device cuda `
  --out results\hangul_core\e2_box_modular\rlt_seed0.json `
  --save-model results\hangul_core\e2_box_modular\rlt_seed0.pt

# E2b matched 예산 (시드 0..2 반복)
.venv-rocm\Scripts\python.exe -m hangul_core.train_box_core `
  --core rlt --steps 1500 --batch-size 64 --train-source benchmark `
  --train-per-length 48 --eval-per-answer 16 --seed 0 --eval-every 250 `
  --log-every 300 --eval-batch-size 256 --device cuda `
  --out results\hangul_core\e2b_box_matched\rlt_seed0.json `
  --save-model results\hangul_core\e2b_box_matched\rlt_seed0.pt

# 집계·테스트
.venv-rocm\Scripts\python.exe -m hangul_core.analyze_core_experiments
.venv-rocm\Scripts\python.exe -m pytest -q
```

## 8. 산출물

| 내용 | 경로 |
|---|---|
| box 지식 팩 | `knowledge/ko_box_v1.json` |
| box 모듈 | `src/hangul_core/box_task.py`, `box_data.py`, `train_box_core.py` |
| E2 main 원자료 | `results/hangul_core/e2_box_modular/{gru,rlt}_seed{0,1,2}.json` |
| E2b 통제 원자료 | `results/hangul_core/e2b_box_matched/{gru,rlt}_seed{0,1,2}.json` |
| 통합 요약(E1+E2) | `results/hangul_core/summary.json` |
| box 테스트 | `tests/test_hangul_core_box.py` |
| E1 보고서 | `docs/HANGUL_CORE_E1_REPORT.md` |
| 전체 설계 지도 | `docs/HANGUL_CORE_BRAINSTORM.md` |

