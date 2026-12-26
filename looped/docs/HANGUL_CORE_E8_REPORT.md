# HANGUL-CORE E8: 조건 분기 과제의 학습 파서와 조건 반사실

작성일: 2026-12-26 (KST), 새 목표 Round 7

## 0. 한 줄 결과

E5 문자 CNN 학습 파서를 세 번째 과제 `color_branch`까지 확장했다.
`branch_start`·`branch_ops` 두 head(합계 **16,906 파라미터**)만 branch train
512예시×2스타일로 학습해, **자연문·축약문 ID+OOD 1024예시 완전 파싱 100%**
(3 seeds)를 얻었다. E7 branch 코어와 연결한 OOD 512예시 검증정답도
**100%**였다.

또 같은 색·연산 열에서 문 열림/닫힘만 뒤집은 **조건 반사실 쌍 72개**에서,
양쪽 prompt 모두 검증정답 100%, gold 최종 상태가 달라지는 72쌍 모두에서
예측 최종 상태도 달라졌다. 두 코어(GRU·RLT)와 세 파서 seed 모두에서 같았다.
한편 학습에 없는 branch 바꿔말하기 12문장은 seed별 66.7~91.7%로,
학습 파서가 조건문 변형에 취약함도 드러났다.

## 1. E8a: branch 학습 표면 파서

### 1.1 구성

- `LearnedKoreanPromptParser`에 optional `branch_knowledge`와
  `branch_start`(6-class)·`branch_ops`(4-class) head 추가.
- 프롬프트 슬롯 분리는 E5와 같은 구조 표시만 사용: `시작:`·`규칙:`·쉼표
  또는 자연문의 `시작 상태는…`, `아래 규칙…`, `마지막 상태는…`.
- branch 어휘 의미 분류는 학습으로만 결정. 지식 팩의 전이표는 예상 상태
  시퀀스 계산(파서 계약)에만 쓰이고, 분류기 feature로는 쓰지 않는다.
- train: `load_branch_benchmark` train 512예시 × 자연문/축약문 = 1024 prompt.
  - branch 시작 head 1024 pair, 규칙 head 각 예시의 연산 수만큼.
  - branch 전용 문자 vocab 40개 (train 문구만), unseen은 UNK.
- 학습 800 steps × batch64 × 2 head, seed0·1·2, CPU.
- branch head 파라미터 16,906. 저장소의 parser 파일은 color/box 호환 클래스도
  포함해 58,880이지만 color/box head는 이 실험에서 학습하지 않았고 branch
  추론에는 사용하지 않는다.

### 1.2 표준 완전 파싱 (3 seeds)

| 스타일 | 평가 수 (ID+OOD) | 완전 파싱 |
|---|---:|---:|
| 자연문 | 1024 | **100%** |
| 축약문 | 1024 | **100%** |

시작 상태와 연산 id열을 모두 gold와 맞춘 비율이며, 3 seeds 모두 100%다.
E7 branch 코어(seed0 GRU·RLT)와 학습 파서를 결합한 OOD 512예시 × 2스타일 ×
2코어 검증정답도 파서 seed0·1·2 모두 **100%**였다.

### 1.3 바꿔말하기 스트레스 (수작업, 미학습)

| head | 문장 수 | seed0 | seed1 | seed2 | 평균 |
|---|---:|---:|---:|---:|---:|
| branch 규칙 | 12 | 91.7% | 66.7% | 66.7% | **75.0%** |
| branch 시작 | 12 | 100% | 100% | 100% | **100%** |

seed1에서 틀린 예:

- “문을 반대로 바꿔” → op3(열림일 때 빨강↔파랑)로 분류 (정답 op0 문 뒤집기)
- “열림과 닫힘을 서로 바꿔” → op3로 분류
- “문이 닫혔을 때만 다음 색으로” → op3로 분류
- “닫힌 경우에만 다음 색으로” → op1(열림일 때 다음)로 분류

branch는 E5 color/box보다 조건 어휘 변형에 더 취약하다. 12문장뿐인 작은
수작업 세트이고 seed 변동이 크므로, 이 수치는 일반화 능력의 추정치라기보다
현재 **미학습 조건 표현에 대한 경고 신호**로 읽어야 한다.

## 2. E8b: 조건 반사실 평가

### 2.1 설계

- 같은 색, 같은 길이16 연산 열에 대해 시작 상태만 `색,열림`과 `색,닫힘`으로
  다른 두 prompt 쌍을 만든다.
- 색 3종 × 24개 연산 열 × 2 문 상태 = **72쌍** (compact).
- 각 prompt를 학습 파서+E7 seed0 코어(GRU, RLT 각각)로 풀고 독립 검증기의
  통과 여부·최종 상태를 비교한다.

### 2.2 결과

| 항목 | 값 |
|---|---:|
| 반사실 쌍 | 72 |
| gold 최종 상태가 달라지는 쌍 | **72/72** |
| 양쪽 모두 검증정답 | **100%** (GRU·RLT, 파서 seed0·1·2 모두) |
| gold가 다른 쌍에서 예측 최종 상태도 다른 비율 | **100%** |

동일한 색·연산 순서임에도 문 상태만 다르면 최종 상태가 달라지며, 모델은 두
경우 모두 gold와 일치했다. 최소한 이 분포에서 모델이 문 상태 비트를 실제로
유지·분기한다는 직접적인 행동 증거다. 이는 “조건을 무시하고 색만 계산”하는
해가 통과할 수 없는 평가다(단, 상태가 완전관측 가능한 합성 과제라는 한계).

## 3. 공통 task 진입점 (작은 정리)

세 과제가 각자 다른 시스템/평가 함수를 갖는 문제를 줄이기 위해
`src/hangul_core/task_registry.py`를 추가했다.

- `TASKS[task]`: 지식 클래스, 시스템 클래스, prompt 파서 이름, 평가 함수,
  기본 지식 팩을 모은 `TaskSpec`.
- `task_from_knowledge_path`, `load_task_knowledge`.
- `system_from_checkpoint(checkpoint, knowledge_path=None, device=...)`:
  지식 팩의 `task`를 보고 `HangulCoreSystem`(color·branch) 또는
  `BoxCoreSystem`(box)를 재구성.
- `evaluate_system(system, examples)`: `color_rewrite`/`color_branch`는
  `evaluate_color_system`, `box_move`는 `evaluate_box_system`로 dispatch.
- `cli.py`가 이 진입점을 사용하며 이제 `color_branch` 체크포인트도 실행.

기존 per-task 모듈을 없애고 하나의 클래스로 다시 쓴 것은 아니다. 현재는
**지식팩→task→system/evaluator를 결정하는 공통 레지스트리**이며, 시스템
클래스 내부의 여전히 남은 중복은 후속 리팩터링 과제다.

테스트: `tests/test_hangul_core_registry.py` (세 task 감지·체크포인트 재구성·
branch CLI), `tests/test_hangul_core_learned_parser.py`에 branch 슬롯/head
계약 추가.

## 4. 한계

- `color_branch`도 합성 6상태 오토마타다. 문 상태가 완전 관측되고, 72쌍의
  반사실은 모델이 조건 비트를 사용하는지 보는 국소 행동 검증이지 인과 메커니즘
  증명은 아니다.
- 학습 파서는 **같은 표면 어휘**의 표준 자연문·축약문에서만 100%이고,
  조건 어휘를 바꿔 말하면 75%(12문장)로 떨어진다. 3 seeds 중 2개가 66.7%.
- E8의 통합·반사실은 E7 **seed0 코어**만 사용했다(E7 seed1·2는 별도의 100%
  결과만 있음). 파서 seed는 0·1·2를 모두 사용.
- branch는 color와 같은 `KoreanKnowledgePack`/`HangulCoreSystem`을 쓰므로
  task 이름만 다르다. box/color/branch의 완전한 `TaskAdapter` 통합은 아직.
- E5와 마찬가지로 한국어 형태소 분석·의미 표현 학습이 아닌 문자 CNN 분류기다.
- E8 비교용 end-to-end 기준선이나 예산 통제(자유도)는 없다. E7 seed0 코어를
  고정한 파서 교체 실험이므로, 100%는 천장까지 포화한 결과다.

## 5. 다음 라운드

1. branch 표면 변형 증강/한국어 형태 정보로 조건 어휘 일반화 끌어올리기.
2. 공통 `TaskAdapter`·시스템 클래스 통합(현재 registry는 dispatch만).
3. 세 번째 과제 이후: **산술·다단계 조건분기·작업기억**으로 확장.
4. E6 재정렬을 branch RLT와 결합한 잔여오류 회복, 반사실 잡음/occlusion 분석.

## 6. 재현 명령

```powershell
cd C:\looped

.venv-rocm\Scripts\python.exe -m hangul_core.train_branch_parser `
  --steps 800 --batch-size 64 --lr 1e-3 --seed 0 --device cpu --threads 1

# seed 1·2: --seed 1/2 --out-dir results\hangul_core\e8_branch_parser_seed{1,2}
.venv-rocm\Scripts\python.exe -m hangul_core.analyze_branch_parser
.venv-rocm\Scripts\python.exe -m pytest -q
```

## 7. 산출물

| 내용 | 경로 |
|---|---|
| E8 학습기 | `src/hangul_core/train_branch_parser.py` |
| branch 파서 표현 | `src/hangul_core/learned_parser.py` (`branch_start`, branch_ops) |
| 3-seed 집계 | `results/hangul_core/e8_branch_parser_aggregate.json` |
| seed별 상세 | `results/hangul_core/e8_branch_parser_seed{0,1,2}/summary.json`, `learned_parser.pt` |
| 공통 task 레지스트리 | `src/hangul_core/task_registry.py` |
| 테스트 | `tests/test_hangul_core_registry.py`, `tests/test_hangul_core_learned_parser.py` |

