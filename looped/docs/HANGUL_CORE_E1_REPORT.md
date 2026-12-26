# HANGUL-CORE E1: 모듈형 한국어 상태사고 첫 수직 슬라이스 보고서

작성일: 2026-12-26 (KST), 새 목표 Round 1  
대상: 새 독립 패키지 `src/hangul_core/`의 v0.0.1 프로토타입

## 0. 한 줄 결과

한국어 prompt를 **외부 지식층**이 상태·연산 심볼로 접지하고, **별도 추론코어**가
상태 전이만 계산하며, **한국어 실현기**가 `<생각>…</생각><답>…</답>`을 쓰고,
**독립 검증기**가 지식 규칙으로 검사하는 구조를 만들었다. 이 구조에서 기존
end-to-end RLT-LM이 **OOD 0%**였던 `color_rewrite`에 대해:

- **RLT 상태코어**: 3-seed 평균 OOD 검증정답 **94.27 ± 5.13%**
  (seed별 90.10·92.71·100%), OOD 최종답 정확도 95.14%, ID 100%.
- **GRU 상태코어**: 3-seed 전부 **ID·OOD 100%** 검증정답.
- 기존과 같은 **1500 steps × batch 64, 같은 train 351 예시**로 맞춘 E1b에서도
  두 코어 모두 **ID·OOD 100%**를 기록했다.

이것은 “한국어로 생각하는 범용 모델”이 아니라 **작은 합성 상태추적 과제에서
모듈 분리가 길이 일반화에 결정적임을 보여주는 첫 수직 슬라이스**다. 지식층의
한국어 파서·규칙·템플릿은 사람이 명시했고, 추론코어는 심볼만 받는다.

## 1. 질문과 사전 가설

**연구 질문(E1).** 기존 한국어 파일럿에서 RLT-LM과 FFN 모두 OOD 0%였던 문제는
한국어 문장 읽기·상태 계산·한국어 생각 생성이 한 작은 모델에 얽혀 있었기
때문인가? 세 기능을 별도 모듈로 분리하면 같은 합성 과제의 길이 일반화가
살아나는가?

**가설.** 지식층이 한국어 표면을 정확히 심볼로 접지하고 실현기가 상태 id를
한국어로 쓰면, 추론코어는 (시작 상태, 연산열) → (상태 궤적)이라는 순수 전이
문제만 학습한다. 따라서 학습 길이 1..8의 조합을 넘어 길이 9·10·12·16으로
일반화할 수 있다.

**반증 조건.** 분리 후에도 코어의 OOD 검증정답이 우연(33.3%)이나 기존 0% 수준에
머물거나, 작은 예산 통제 E1b에서 사라지면 “모듈 분리가 병목을 풀었다”는
주장은 기각·수정한다.

## 2. 구현한 모듈과 계약

`docs/HANGUL_CORE_BRAINSTORM.md`의 30개 후보 중 K1·K2·L4·T1·C1·C2를 구현했다.

| 모듈 | 파일 | 입력 → 출력 | 가중치 |
|---|---|---|---|
| 지식 팩 | `knowledge/ko_color_v1.json`, `src/hangul_core/knowledge.py` | 한국어 prompt → 시작 상태 id, 연산 id열, 규칙 기대 궤적 | 없음(사람이 명시) |
| 추론코어(GRU) | `src/hangul_core/cores.py:GRUStateCore` | start id·op ids·lengths → 각 단계 상태 로짓 | 83,715 |
| 추론코어(RLT) | `src/hangul_core/cores.py:RLTStateCore` | 위와 동일 | 81,539 |
| 한국어 실현기 | `src/hangul_core/realizer.py` | 상태 id 궤적 → `<생각>…</생각><답>…</답>` | 없음 |
| 검증기 | `src/hangul_core/verifier.py` | prompt + 완성 → 형식/전이/답 독립 판정 | 없음 |
| 오케스트레이터 | `src/hangul_core/orchestrator.py` | 한국어 prompt → `SystemAnswer` | — |
| CLI | `src/hangul_core/cli.py` | 저장 체크포인트로 한 prompt 응답 | — |

핵심 데이터 계약:

```text
Korean prompt
  --지식팩.parse_color_prompt--> start_state_id (0..2), operation_ids (0..4)^L
  --추론코어.forward-----------> logits [L, 3]  (연산 직후 상태마다)
  --argmax + realizer----------> 한국어 생각 궤적 + 한국어 답
  --verifier-------------------> 형식·모든 전이·최종답이 지식 규칙과 일치?
```

**오라클 누출 방지.** 추론코어의 `forward`는 `start_state`, `op_ids`, `lengths`만
받는다. 지식 팩의 전이표나 정답 궤적은 받지 않는다. 평가용 `CoreSequence`에는
비교용 target이 들어 있지만 `_predict_after`는 이를 읽지 않는다. 이를
`test_inference_path_never_reads_gold_targets_from_core_sequence`로 고정했다.
지식 전이표는 (a) 학습 표적 생성, (b) 사후 검증에만 쓰인다.

**한국어 표면의 외부성.** 상태 이름 `빨강/파랑/노랑`, 규칙 별칭
`다음 색/다음 색으로`, `빨강↔파랑` 등, thought/answer 템플릿은 지식 팩 JSON에
있다. 같은 숫자 코어를 다른 한국어 상태 이름으로 실현하는 표면 교체 테스트가
`tests/test_hangul_core.py`에 있다. 현재 파서는 정규식 한국어 어휘 조회이며
학습된 언어 이해 모듈이 아니다.

## 3. 프로토콜

### 3.1 데이터

- 과제: 기존 한국어 `color_rewrite` (3색, 5개 순열 규칙; 길이=연산 수).
- ID 평가: 길이 1..8, 351 예시(compact 질문; 이전 파일럿과 동일).
- OOD 평가: 길이 9·10·12·16 각 48, 총 192 예시; 답 세 종이 길이별 균형.
- 같은 지식팩으로 **자연문 한국어 prompt**(`시작 색은 …이야. …맞바꿔.`)도
  평가했다. 토큰화하지 않고 지식층이 직접 grounding한다.
- 데이터·지식 일치 검증: 평가에 쓰는 모든 예시에서 지식팩이 만든 기대 궤적이
  벤치마크 gold state trace와 정확히 같음을 assert했다. 불일치가 하나라도 있으면
  평가가 중단된다.

### 3.2 두 예산

| 이름 | 학습 데이터/예산 | 목적 |
|---|---|---|
| **E1 main** | 합성 무작위 길이 1..8, 시작 3종·연산 5종 균등; 2000 steps × batch 256 = 512k 시퀀스; seeds 0·1·2 | 코어가 충분한 데이터로 OOD 전이 규칙을 배울 수 있는지 |
| **E1b matched** | 기존 파일럿 train 351 예시를 심볼열로 변환해 샘플링; **1500 steps × batch 64 = 96k 시퀀스**; seeds 0·1·2 | 이전 RLT-LM/FFN과 같은 스텝·배치·학습 예시 수 통제 |

공통 최적화: AdamW lr 1e-3, betas .9/.95, weight_decay .01, warmup 5%+cosine,
grad clip 1.0. RLT 초기화는 이전 1단계에서 채택한 `init_scale=0.5`; GRU는 표준
초기화.

- **RLTStateCore**는 기존과 같은 RLT-lite 블록을 새로 초기화한 상태코어다.
  입력 토큰 `[start_state, op1,…,opL]`(vocab 9: 상태3+연산5+pad1)로 각 연산
  직후 상태를 3-class로 예측한다. 이전 체크포인트는 전혀 로드하지 않는다.
  `d_model=64, n_heads=4, d_ff=128, max_pos=32`, 81,539 파라미터.
- **GRUStateCore**는 시작 상태 임베딩을 초기 은닉상태로 사상하고 연산 임베딩을
  `nn.GRU(d_model=64, hidden=128)`에 순차 입력해 3-class 상태를 읽는다.
  83,715 파라미터. ROCm의 MIOpen GRU 커널 컴파일 오류(`type_traits` 누락)가 있어
  GRU는 CPU로 학습했다. RLT는 GPU로 학습했다. 이로 인한 시간 비교는 하지 않는다.

### 3.3 채점

- `answer_accuracy`: 마지막 예측 상태가 gold 최종 상태와 같음.
- `thought_exact_accuracy`: 시작 상태를 포함한 전체 상태 궤적이 gold와 같음.
- `verified_rate`: 실현된 한국어 완성이 (a) 정확한 두 태그 형식, (b) 지식 규칙과
  맞는 모든 상태 전이, (c) 일치하는 답을 모두 만족. 별도 `KoreanTraceVerifier`
  판정이며 코어 로짓이나 gold 완성을 보지 않는다.
- `state_token_accuracy`: 전체 상태 토큰(시작 포함) 위치별 정확도.

## 4. 결과

### 4.1 주 결과 (3 seeds 평균 ± 표본SD)

| 실행 | 코어 | 파라미터 | ID 검증정답 | OOD 답 정확도 | OOD 생각 전체 | **OOD 검증정답** | OOD 상태토큰 |
|---|---|---:|---:|---:|---:|---:|---:|
| E1 main | GRU | 83,715 | 100% | 100% | 100% | **100.0%** | 100% |
| E1 main | RLT | 81,539 | 100% | 95.14 ± 4.70% | 94.27 ± 5.13% | **94.27 ± 5.13%** | 98.94 ± 0.95% |
| E1b matched | GRU | 83,715 | 100% | 100% | 100% | **100.0%** | 100% |
| E1b matched | RLT | 81,539 | 100% | 100% | 100% | **100.0%** | 100% |

이전 end-to-end 참조(같은 과제, 다른 아키텍처·표현):

| 이전 파일럿 (3 seeds) | 파라미터 | ID 자유생성 완전정답 | OOD 자유생성 완전정답 |
|---|---:|---:|---:|
| RLT-lite init05 LM | 128,950 | 77.8% | **0.0%** |
| FFN d2/dff176 LM | 128,854 | 36.5% | **0.0%** |

새 코어는 파라미터가 더 적고(8.2만 vs 12.9만), 이전 모델처럼 자연어 문장을
자기회귀 생성하지 않는다. 그러므로 위 비교는 “같은 과제에서 기존 결과 0% 대비
강한 존재 증명”이지 **엄밀한 단일변수 인과 비교가 아니다**. E1b는 예산·학습
예시를 이전과 맞춘 통제로 이 결론을 일부 보강한다.

### 4.2 seed별 OOD

| 코어/예산 | seed 0 | seed 1 | seed 2 |
|---|---:|---:|---:|
| E1 main GRU — 검증정답 | 100% | 100% | 100% |
| E1 main RLT — 검증정답 | 90.10% | 92.71% | 100% |
| E1 main RLT — 답 정확도 | 90.63% | 94.79% | 100% |
| E1b matched GRU — 검증정답 | 100% | 100% | 100% |
| E1b matched RLT — 검증정답 | 100% | 100% | 100% |

### 4.3 길이별 OOD (3 seeds 평균)

E1 main RLT:

| 길이 | n/seed | 답 정확도 | 검증정답 | 상태토큰 정확도 |
|---:|---:|---:|---:|---:|
| 9 | 48 | 100% | 100% | 100% |
| 10 | 48 | 98.61% | 98.61% | 99.81% |
| 12 | 48 | 95.14% | 94.44% | 99.04% |
| 16 | 48 | 86.81% | 84.03% | 96.90% |

E1 main GRU와 E1b GRU/RLT는 길이 9·10·12·16 모두 100%였다.

### 4.4 자연문 한국어 prompt

같은 체크포인트·같은 지식팩으로 축약형 대신 원래 자연문
(`시작 색은 파랑이야. 아래 규칙을 … 파랑과 노랑을 맞바꿔.`)을 넣어도
OOD 검증정답은 E1 main RLT 94.27%, GRU 100%, E1b 양쪽 100%로 compact와
같았다. 지식층의 한국어 별칭 처리가 두 표면을 모두 grounding했다.

### 4.5 실제 생성 예 (저장 체크포인트 재로드, 길이 16 OOD)

GRU seed 0에 아래 compact 한국어 prompt를 넣은 출력(일부):

```text
시작: 파랑
규칙: 빨강↔파랑, 빨강↔파랑, 빨강↔파랑, 이전 색, 이전 색, 빨강↔노랑,
      이전 색, 파랑↔노랑, 다음 색, 이전 색, 파랑↔노랑, 파랑↔노랑,
      빨강↔파랑, 빨강↔파랑, 다음 색, 빨강↔파랑
마지막 색은?

출력: <생각>파랑→빨강→파랑→빨강→노랑→파랑→파랑→빨강→빨강→파랑→빨강→빨강→빨강→파랑→빨강→파랑→빨강</생각><답>빨강</답>
```

`verify_completion`과 `KoreanTraceVerifier` 모두 통과했고 gold와 일치한다.
CLI로도 같은 경로를 실행할 수 있다(아래 재현 명령).

## 5. RLT 코어가 틀린 곳: 실패 분석

E1 main RLT의 seed 0·1은 192개 OOD 중 각각 19개·14개를 틀렸고 seed 2는
전부 맞혔다. 틀린 예의 **첫 오류 위치**는 seed 0에서 전부 9번째 상태(인덱스 9)
이후, seed 1도 전부 9번째 이후였다. 즉 길이 9까지는 전부 맞고, 길이 10~16에서
앞부분을 정확히 따라가다가 늦게 한두 상태가 미끄러지는 형태였다. 자세한
예시·카운트: `results/hangul_core/e1_modular/rlt_seed0_1_failure_analysis.json`.

하지만 같은 RLT 구조가 E1b(1500×64·benchmark train)에서는 세 seed 모두 100%다.
따라서 이는 RLT 상태코어의 필연적 한계라기보다 **최적화/데이터 순서에 민감한
후기 상태 드리프트**로 해석해야 한다. “RLT가 GRU보다 열등하다” 혹은 “더 많은
데이터가 해롭다”는 결론은 n=3·단일 과제에서 내리지 않는다.

왜 이전 end-to-end RLT-LM은 OOD 0이었는데 심볼 상태코어는 90~100%인가? 이번
실험은 (1) 파서·실현기·검증기 분리, (2) 예측 대상이 자연어 완성 토큰이 아니라
3-class 상태 id, (3) 과정 전체의 밀집 감독이라는 세 변화를 동시에 넣었다.
어느 변화가 가장 컸는지는 아직 분리하지 못했다. 그 분해가 다음 라운드의
중요한 실험이다.

## 6. 한계와 반증 관점

- **과제가 작다.** 3색·5규칙·길이≤16. “한국어 추론 전용 모델”의 증거로는
  최소 수직 슬라이스이며, 범용 추론/언어 이해 주장이 전혀 아니다.
- **언어층은 사람이 설계했다.** 파서는 정규식 어휘 조회, 지식은 사람이 쓴
  전이표, 실현은 템플릿이다. 모델이 한국어를 “읽고 쓴” 것이 아니라, 외부
  지식/언어 모듈이 접지와 실현을 맡고 신경코어가 상태 전이만 학습했다.
- **잠재 상태의 내적 언어성은 측정 불가.** 한국어 thought 표면은 생성하지만
  내부가 주관적으로 한국어인지 주장하지 않는다. 영어 토큰·영어 CoT·번역문은
  사용하지 않았다.
- **단일 과제·3 seeds.** 모든 OOD 100%는 이 과제의 192 예시에서만. 다른
  지식·문법·산술·긴 문단으로의 외적 타당도는 없다.
- **예산·아키텍처 동일 아님.** E1 main은 이전보다 큰 512k 합성 시퀀스. E1b는
  같은 1500×64·train351이지만 여전히 파라미터 수·입력표현이 다르다. 100%는
  천장 효과가 있어 방법 간 우열을 가리기 어렵다.
- **평가자가 지식팩과 같은 규칙을 쓴다.** 검증기가 지식 규칙을 재생하므로,
  지식 규칙 자체가 틀리면 모델도 검증도 같은 방식으로 틀릴 수 있다. 현재
  지식 표는 사람이 검토했고 벤치마크 gold와 대조했지만, 지식 정합성은 별도
  검증이 필요하다.

## 7. 다음 라운드 액션

1. **과제 2 확장:** `box_move` 지식 팩을 추가해 같은 상태코어·실현기·검증기
   계약으로 평가한다. 지식/표면만 바꿔 새 과제를 꽂을 수 있는지 본다.
2. **병목 분해:** (a) 심볼 상태 head vs 자연어 완성 LM, (b) 과정 감독, (c) 파서
   분리를 각각 통제해 OOD 향상의 기여를 분리한다.
3. **학습 한국어 표면 모듈:** 고정 별칭 파서/템플릿을 넘어, 한국어 문장 변형을
   견디는 별도 학습 모듈(형태소·자모 특징)을 시험한다. 강한 언어 이해라는
   과장 없이 오류 유형을 측정한다.
4. **기억 계층:** 작업기억·지식 버전·검색 지식층을 분리해 지식/표면 교체와
   상태 추적을 동시에.
이전 목표의 3단계 depth-loop는 이미 OOD 이득 없음으로 기각했으므로 이번 모듈형 코어에는
채택하지 않는다.

## 8. 재현 명령

```powershell
cd C:\looped

# E1 main, RLT 상태코어 (GRU는 --core gru --device cpu --threads 1)
.venv-rocm\Scripts\python.exe -m hangul_core.train_color_core `
  --core rlt --steps 2000 --batch-size 256 --lr 1e-3 --weight-decay 0.01 `
  --warmup-frac 0.05 --seed 0 --eval-every 250 --log-every 400 `
  --eval-batch-size 256 --device cuda `
  --out results\hangul_core\e1_modular\rlt_seed0.json `
  --save-model results\hangul_core\e1_modular\rlt_seed0.pt

# E1b 예산 통제, RLT (시드 0..2 반복)
.venv-rocm\Scripts\python.exe -m hangul_core.train_color_core `
  --core rlt --steps 1500 --batch-size 64 --train-source benchmark `
  --train-per-length 48 --eval-per-answer 16 --seed 0 --eval-every 250 `
  --log-every 300 --eval-batch-size 256 --device cuda `
  --out results\hangul_core\e1b_matched\rlt_seed0.json `
  --save-model results\hangul_core\e1b_matched\rlt_seed0.pt

# 집계
.venv-rocm\Scripts\python.exe -m hangul_core.analyze_core_experiments

# 한 prompt CLI 데모 (이미 학습된 GRU 체크포인트, CPU)
$p = "시작: 빨강`n규칙: 다음 색, 빨강↔파랑`n마지막 색은?`n"
.venv-rocm\Scripts\python.exe -m hangul_core.cli `
  --checkpoint results\hangul_core\e1_modular\gru_seed0.pt --prompt $p --device cpu

# 전체 테스트
.venv-rocm\Scripts\python.exe -m pytest -q
```

## 9. 산출물

| 내용 | 경로 |
|---|---|
| 브레인스토밍·로드맵 | `docs/HANGUL_CORE_BRAINSTORM.md` |
| 지식 팩(규칙·어휘·템플릿) | `knowledge/ko_color_v1.json` |
| 새 패키지 | `src/hangul_core/` |
| E1 main 원자료 | `results/hangul_core/e1_modular/{gru,rlt}_seed{0,1,2}.json` |
| E1b 통제 원자료 | `results/hangul_core/e1b_matched/{gru,rlt}_seed{0,1,2}.json` |
| 체크포인트 | 같은 폴더의 `*.pt` |
| 통합 요약 | `results/hangul_core/summary.json` |
| 재로드 검증 | `results/hangul_core/checkpoint_reload.json` |
| RLT 실패 위치 | `results/hangul_core/e1_modular/rlt_seed0_1_failure_analysis.json` |
| 단위 테스트 | `tests/test_hangul_core.py` |
