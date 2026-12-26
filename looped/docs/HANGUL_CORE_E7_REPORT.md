# HANGUL-CORE E7: 세 번째 과제 — 조건 분기 상태기계 `color_branch`

작성일: 2026-12-26 (KST), 새 목표 Round 6

## 0. 한 줄 결과

새 한국어 지식 팩 `knowledge/ko_branch_v1.json`은 상태를 **(색, 문 열림/닫힘)
6종**으로 두고, 문 상태에 따라 효과가 달라지는 조건부 규칙 4종을 담는다.
기존 정규식 지식층·실현기·검증기·**같은 GRU/RLT 상태코어 클래스**로 3 seeds를
학습한 결과, 두 코어 모두 **ID 512예시·OOD 512예시(길이 9·10·12·16 각 128)에서
검증정답 100%**를 기록했다. 자연문 prompt에서도 100%였다.

이 과제는 단순 색 순열 암기가 아니라 “문이 열려 있을 때만 다음 색으로”와
“닫혀 있을 때만 다음 색으로”처럼 **조건 비트를 함께 기억하고 분기**해야 한다.
모듈형 상태코어가 세 번째 과제로도 확장됨을 보여준다.

## 1. 과제 정의

상태 six:

| id | 상태 | id | 상태 |
|---:|---|---:|---|
| 0 | 빨강,열림 | 1 | 빨강,닫힘 |
| 2 | 파랑,열림 | 3 | 파랑,닫힘 |
| 4 | 노랑,열림 | 5 | 노랑,닫힘 |

규칙 네 개:

1. `문 상태를 뒤집어`: 색을 유지하고 문 열림/닫힘만 반대로.
2. `열려 있으면 다음 색으로`: **열린 상태에서만** 빨강→파랑→노랑→빨강;
   닫힌 상태의 색은 유지.
3. `닫혀 있으면 다음 색으로`: **닫힌 상태에서만** 색을 다음으로;
   열린 상태는 유지.
4. `열려 있으면 빨강과 파랑을 맞바꿔`: **열린 상태에서만** 빨강↔파랑;
   닫힌 상태는 유지.

네 규칙 모두 6개 상태의 permutation으로 지식 팩을 검증했다. 조건부 규칙은
조건이 맞는 상태에서만 작용하고 다른 문 상태는 고정하므로, “무조건 적용되는
색 순열”이 아니라 **조건 분기 오토마타**다.

예 (OOD 길이 16, compact):

```text
시작: 파랑,닫힘
규칙: 열려 있으면 빨강과 파랑을 맞바꿔, 열려 있으면 다음 색으로,
      문 상태를 뒤집어, 문 상태를 뒤집어, 닫혀 있으면 다음 색으로, …
마지막 상태는?

<생각>파랑,닫힘→파랑,닫힘→…→노랑,열림</생각><답>노랑,열림</답>
```

## 2. 구현

- `knowledge/ko_branch_v1.json` — 상태6·규칙4·한국어 별칭·전이표·사고/답 템플릿.
- `src/hangul_core/knowledge.py` — `KoreanKnowledgePack`이 task
  `color_branch`도 허용하도록 확장. 기존 color_rewrite 검증·테스트는 유지.
- `src/hangul_core/branch_data.py` — train 512(길이1..8×64), ID 512(1..8×64),
  OOD 512(9·10·12·16×128) 생성. compact/natural 두 한국어 prompt 스타일.
  기존 `KoreanTaskExample` 형식과 호환.
- `src/hangul_core/train_color_core.py --task branch --knowledge knowledge/ko_branch_v1.json`
  — **새 코어 코드 없이** 기존 상태코어 학습기를 재사용.
- 테스트 `tests/test_hangul_core_branch.py`: 조건별 전이 검증, 파서/실현기/
  검증기 roundtrip, 조건 위반 경로 거부, target 누출 없음.

## 3. 프로토콜

- 코어: `GRUStateCore(n_states=6, n_operations=4, d_model=64, hidden=128)`
  **84,230 파라미터**; `RLTStateCore(n_states=6, n_operations=4, d_model=64,
  d_ff=128, n_heads=4, max_pos=32, init_scale=0.5)` **81,862 파라미터**.
  둘 다 색/문 문자열이 아니라 상태 id와 연산 id만 입력받는다.
- 학습: 길이 1..8 균등 무작위 시작·연산, 2000 steps × batch256, seeds 0·1·2;
  AdamW lr1e-3, wd.01, warmup5%+cosine, clip1.0.
- 평가: ID 길이1..8 64개/길이, OOD 길이9·10·12·16 128개/길이; compact/natural
  모두. `verified_rate`는 독립 한국어 검증기가 생각 궤적·답을 모두 통과시킨 비율.
- GRU는 CPU threads1, RLT는 GPU.

## 4. 결과 (3 seeds 평균 ± 표본SD)

| 코어 | 파라미터 | ID 검증정답 | OOD 검증정답 | OOD 답 정확도 | OOD 생각 전체 | 자연문 OOD |
|---|---:|---:|---:|---:|---:|---:|
| GRU | 84,230 | 100% | **100%** | 100% | 100% | 100% |
| RLT | 81,862 | 100% | **100%** | 100% | 100% | 100% |

- seed별 모두 100% (GRU 0·1·2; RLT 0·1·2).
- OOD 길이별 9·10·12·16 모두 100%.
- `color_branch` OOD는 seed당 512예시로, E1/E2의 192예시보다 크다.
- 초기 정확도는 15–20% 수준(6-class 우연 16.7%)에서 시작해 500스텝 이전에
  OOD 100%에 도달했다.

### 4.1 이전 세 과제와 비교

| 과제 | 상태 수 | 연산 수 | GRU OOD 검증정답 | RLT OOD 검증정답 |
|---|---:|---:|---:|---:|
| color_rewrite (E1b) | 3 | 5 | 100% | 100% |
| box_move (E2b) | 6 | 5 | 100% | 100% |
| **color_branch (E7)** | **6** | **4** | **100%** | **100%** |

세 과제 모두에 코어 아키텍처는 그대로고 상태·연산 수와 지식 팩·데이터만
바뀌었다. `color_branch`는 문 상태 비트를 조건으로 삼아 “조건을 기억하지
않으면 풀 수 없는” 과제라는 점에서 이전의 순수 순열 합성과 다르다.

## 5. 한계

- 또 하나의 작은 합성 상태기계(6 상태·4 규칙)다. “한국어로 생각하는 전용
  모델”의 범용성을 보인 것은 아니며, 산술·다단계·문단 추론은 아직이다.
- 지식 팩의 전이표·어휘·템플릿은 사람이 작성했다. `color_branch`는 아직
  **E5 학습 파서**를 학습하지 않았고 기존 정규식 `KoreanKnowledgePack` 파서를
  쓴다. 학습 파서의 일반화 실험은 color/box만 수행했다.
- 자연문 prompt는 생성기가 만든 제한된 문형이며 임의의 한국어 문장이 아니다.
- 3 seeds·단일 데이터 seed. 100%는 천장 효과가 있어 코어 간 우열을 가리지
  못한다. 정답 우연 수준(6-class)은 1/6이지만, 베이스라인별 세부 비교는 하지
  않았다.
- 여전히 사람이 정한 `extract`/템플릿/검증기를 사용한다. “내적 언어”를
  증명하지 않으며, 생성된 표면이 한국어 사고 형식이라는 공학적 의미만 가진다.
- E1/E2처럼 예산 통제 비교(E7b)는 하지 않았다. E7은 새 과제 확장성에 대한
  첫 결과다.

## 6. 다음 라운드

1. **공통 TaskAdapter**로 color/box/branch의 parse·realize·verify·evaluate를
   한 레지스트리로 통합. 지금은 세 과제가 각자 다른 파일/함수에 있다.
2. `color_branch`에도 **학습 파서 E5**를 연결하고, 미학습 조건 표현 변형에서
   학습 파서가 조건 의미를 제대로 구분하는지 평가.
3. **조건 반사실 검증:** 같은 동작 열에 문 상태만 바꿔 결과가 달라지는 쌍을
   구성해, 코어가 문 비트를 실제로 사용하는지 통제 평가.
4. **E7b 예산 통제**와 E6 재정렬을 branch RLT에도 적용해 잔여 오류 분석.
5. 산술/다단계 과제 또는 작업기억 계층으로 범위 확장.

## 7. 재현 명령

```powershell
cd C:\looped

# GRU branch seed0 (RLT는 --core rlt --device cuda)
.venv-rocm\Scripts\python.exe -m hangul_core.train_color_core `
  --task branch --knowledge knowledge\ko_branch_v1.json `
  --core gru --steps 2000 --batch-size 256 --lr 1e-3 --weight-decay 0.01 `
  --warmup-frac 0.05 --seed 0 --eval-every 250 --log-every 400 `
  --eval-batch-size 256 --threads 1 --device cpu `
  --out results\hangul_core\e7_branch\gru_seed0.json `
  --save-model results\hangul_core\e7_branch\gru_seed0.pt

.venv-rocm\Scripts\python.exe -m hangul_core.analyze_core_experiments
.venv-rocm\Scripts\python.exe -m pytest -q
```

## 8. 산출물

| 내용 | 경로 |
|---|---|
| 조건 분기 지식 팩 | `knowledge/ko_branch_v1.json` |
| 데이터·생성기 | `src/hangul_core/branch_data.py` |
| 공유 학습기 branch 옵션 | `src/hangul_core/train_color_core.py --task branch` |
| E7 원자료 | `results/hangul_core/e7_branch/{gru,rlt}_seed{0,1,2}.json` |
| 통합 요약 | `results/hangul_core/summary.json` (`groups.e7_branch`) |
| 테스트 | `tests/test_hangul_core_branch.py` |
