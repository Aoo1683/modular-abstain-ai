# HANGUL-CORE E11: number_mod10용 학습 파서

작성일: 2026-12-26 (KST), 새 목표 Round 10

## 0. 한 줄 결과

네 번째 과제 `number_mod10`에도 학습 파서를 붙였다. `number_start`(10-class)와
`number_ops`(5-class) 두 문자 CNN head(합계 **16,815 파라미터**)를 number train
512예시 × 자연문/축약문으로만 학습한 결과, **자연문·축약문 1152예시(ID+OOD)
완전 파싱이 3 seeds 모두 100%**였다.

E9의 GRU seed0·장기학습 RLT seed0에 연결한 OOD 640예시 통합 평가도 두 스타일
모두 **100%**였다. 이로써 color·box·branch·number **네 과제 모두** 손으로 쓴
별칭 조회 대신 학습된 한국어 표면 파서를 사용할 수 있다.

## 1. 구성

- `LearnedKoreanPromptParser`에 optional `number_knowledge`와 두 head 추가:
  - `number_start`: 시작 숫자 문구 → 10개 수 상태 id
  - `number_ops`: 규칙 문구 → +1/+2/+3/−1/−2 연산 id
- 프롬프트 슬롯 분리는 기존 구조 표시(`시작:`, `규칙:`, 쉼표, 자연문의
  `아래 규칙…`, 마지막 질문 줄)를 그대로 사용하고, 어느 수·연산인지는 학습된
  CNN이 결정한다.
- 학습 데이터: `load_number_benchmark` train 512예시 × 2 스타일
  - 시작 pair 1024, 규칙 pair 4608.
  - train 문구에서만 문자 vocab 28개.
- 각 head 800 steps × batch64, AdamW lr1e-3, seed0·1·2, CPU.
- 학습한 number 두 head 16,815 파라미터. 저장 parser 파일에는 color/box 호환
  head도 있지만 이 실험에서는 학습·사용하지 않는다.
  파일 전체 파라미터 수는 57,349.

## 2. 결과

### 2.1 표준 완전 파싱 (3 seeds, parser seed 0·1·2)

| 스타일 | 평가 수 (ID+OOD) | 완전 파싱 |
|---|---:|---:|
| number 자연문 | 1152 | **100%** |
| number 축약문 | 1152 | **100%** |

여기서 완전 파싱은 시작 상태 id와 연산 id열을 모두 해당 문제의 gold와 맞춘
비율이다. 세 parser seed 모두 100%다. 시작 head·연산 head 정확도도 각각 100%.

### 2.2 고정 코어와의 통합 OOD (number, 640예시/스타일)

| 코어 체크포인트 | 자연문 OOD 검증정답 | 축약문 OOD 검증정답 |
|---|---:|---:|
| E9 GRU seed0 (2000 steps) | **100%** | **100%** |
| E9 RLT seed0 (6000 steps) | **100%** | **100%** |

각 parser seed(0·1·2)에서 모두 같은 100%였다. RLT의 **2000-step 실패 체크포인트**나
다른 코어 seed 전체와는 통합하지 않았다. 즉 “학습 파서가 실패하는 RLT까지
구제한다”는 실험이 아니다. 그저 표준적인 100% 코어에 학습 파서를 꽂아도
파이프라인이 정상 작동함을 확인한 회귀 테스트다.

## 3. 의미

- 이제 4개 과제 모두 **문장→상태/연산 심볼 변환을 문자 CNN으로 학습**한다.
  color·box·branch의 E5/E8/E10 파서와 같은 계약이다.
- State core는 여전히 정수 id만 받고, 실현기·검증기는 지식 팩을 사용한다.
  “한국어 표면→심볼”와 “심볼→한국어 사고/답”의 모듈 경계가 네 과제에서 같아졌다.
- 수 과제의 시작 숫자는 영~구 단음절이고 연산 문구도 5종뿐이라, 표준 100%는
  쉬운 lexical closure 결과다. **자유로운 수 표현·수학 문장제 파서가 아니다.**

## 4. 한계

- number에 대한 **미학습 바꿔말하기 스트레스는 평가하지 않았다.**
  E10의 증강처럼 “수에 1을 보태”, “하나 증가” 같은 변형을 넣지 않았다.
  표준 ID/OOD는 train과 같은 어휘를 재사용한다.
- 통합은 seed0 코어 두 개(GRU 2000, RLT 6000)·두 스타일만 확인했다.
- number head 16,815 파라미터는 전체 parser 파일(57,349)과 다르며, 파일에는
  학습하지 않은 color/box head가 호환용으로 함께 저장되어 있다.
- 수 과제 자체가 mod 10 순환 상태기계다. 일반 산술/받아올림/문장제가 아니다.
- parser 3 seeds뿐이며 데이터 seed는 하나다. E9의 2000-step RLT 실패를
  파서 문제로 오해하면 안 된다. 그 실패는 **추론코어가 OOD 상태 계산을
  못한 것**이고, 파서는 그와 별개다.

## 5. 다음 라운드

1. number 학습 파서의 **바꿔말하기 스트레스** 작성·평가와 형태 변형 증강.
2. 작업기억(스택·카운터) 또는 받아올림이 필요한 더 어려운 과제 E12.
3. E6 빔 재정렬을 RLT number 2000-step 실패에 적용해 회복 가능성 측정.
4. 시스템 클래스 공통화: 현재 task registry dispatch 위에 남은 per-task 중복 정리.

## 6. 재현 명령

```powershell
cd C:\looped

.venv-rocm\Scripts\python.exe -m hangul_core.train_number_parser `
  --steps 800 --batch-size 64 --lr 1e-3 --seed 0 --device cpu --threads 1

# seed1·2: --seed 1/2 --out-dir results\hangul_core\e11_number_parser_seed{1,2}
.venv-rocm\Scripts\python.exe -m hangul_core.analyze_number_parser
.venv-rocm\Scripts\python.exe -m pytest -q
```

## 7. 산출물

| 내용 | 경로 |
|---|---|
| number 파서 학습기 | `src/hangul_core/train_number_parser.py` |
| 파서 확장 | `src/hangul_core/learned_parser.py` (`number_start`, `number_ops`) |
| 3-seed 집계 | `results/hangul_core/e11_number_parser_aggregate.json` |
| seed별 상세·체크포인트 | `results/hangul_core/e11_number_parser_seed{0,1,2}/summary.json`, `learned_parser.pt` |
| 테스트 | `tests/test_hangul_core_learned_parser.py`에 number head 계약 추가, 전체 71 passed |

