# HANGUL-CORE E12: 괄호 깊이 추적 — 비가역 경계를 가진 작업기억 과제

작성일: 2026-12-26 (KST), 새 목표 Round 11

## 0. 한 줄 결과

다섯 번째 과제 **`bracket_depth`**를 추가했다. 여는 괄호는 깊이 +1, 닫는
괄호는 −1이고, 깊이 0에서 닫거나 깊이 24에서 더 열면 **흡수 오류 상태**로
들어가는 비가역 전이를 포함한다. 2000×256·3 seeds 결과:

- **GRU**: ID 99.80%, OOD 검증정답 **95.36 ± 1.41%** — 거의 풀지만 아직 완전하지 않음.
- **RLT**: ID 99.87%, OOD 검증정답 **72.55 ± 1.95%** — 길이 외삽이 크게 무너짐.
- 긴 길이일수록 나빠진다: GRU 길이24 **84.1%**, RLT 길이24 **39.6%**.
- RLT seed0을 6000 steps로 늘려도 OOD는 **72.03%**로 회복되지 않았다
  (중간 3000 step에서 87.2%까지 갔다가 다시 하락). GRU seed0은 93.9→96.1%.

이 과제는 현재 모듈형 상태코어의 **한계를 보인다.** 다섯 과제가 모두 100%는
아니며, 특히 24스텝 전 구간이 맞아야 하는 엄격한 검증에서 아직 실패한다.

## 1. 과제 정의 (`knowledge/ko_bracket_v1.json`)

- 상태 26개: `깊이0`…`깊이24` + `깊이오류`(id25, 흡수 상태).
- 연산 2개:
  - `여는 괄호`(id0): 깊이 d<24이면 d+1; d=24이면 25; 오류는 25로 유지.
  - `닫는 괄호`(id1): 깊이 d>0이면 d−1; d=0이면 25; 오류는 25로 유지.
- **permutation이 아니다.** 기존 color/box/branch/number 지식 팩은 모든 전이가
  쌍대(MECE)였지만, bracket_depth는 의도적으로 0→25·24→25로 합쳐지는
  비가역 경계 전이를 가진다. `KoreanKnowledgePack`은 `bracket_depth`에 한해
  비순열 전이를 허용하고 모든 전이 target의 범위는 검사한다.
- compact 예: `시작: 깊이1 / 규칙: 여는 괄호, 닫는 괄호, 닫는 괄호 / 마지막 깊이는?`
- 자연문 예: `시작 깊이는 깊이1이야. 아래 규칙을 순서대로 적용해. 여는 괄호. … 마지막 깊이는 뭐야?`
- 시작 깊이는 **0..8 무작위**; train 512(길이1..8×64), ID 512, OOD 640
  (길이 9·10·12·16·24 ×128), 자연문/축약문 각각.
- `src/hangul_core/bracket_data.py`의 커스텀 샘플러는 학습 시작 깊이를
  0..8로 제한한다(일반 sampler는 오류 상태까지 균일 추출하므로 부적합).

## 2. 프로토콜

- GRU 87,962 파라미터 / RLT 84,314 파라미터, d_model64·hidden128 등 기존과 동일.
- 2000 steps×batch256, AdamW lr1e-3·wd.01·warmup5%+cosine, clip1.0, seeds0·1·2;
  GRU CPU 1thread, RLT GPU.
- `train_color_core.py --task bracket --knowledge knowledge/ko_bracket_v1.json`.
- 추가 탐색: seed0만 6000 steps cosine schedule; 별도 폴더에 저장.
- 과제별 prior 기준선은 없다. OOD 답 분포는 오류 상태 27.8%, 나머지가 여러
  깊이에 퍼져 있다.

## 3. 결과 (2000 steps, 3 seeds 평균 ± SD)

| 코어 | 파라미터 | ID 검증정답 | OOD 검증정답 | OOD 답 정확도 | OOD 상태토큰 |
|---|---:|---:|---:|---:|---:|
| GRU | 87,962 | 99.80% | **95.36 ± 1.41%** | 95.73% | 98.99% |
| RLT | 84,314 | 99.87% | **72.55 ± 1.95%** | 76.82% | 92.71% |

RLT seed별 OOD 검증정답: seed0 **72.50%**, seed1 **70.63%**, seed2 **74.53%**.
GRU seed별: seed0 **93.91%**, seed1 **96.72%**, seed2 **95.47%**.

### 길이별 OOD (3-seed 평균)

| 길이 | GRU 검증정답 | RLT 검증정답 | GRU 상태토큰 | RLT 상태토큰 |
|---:|---:|---:|---:|---:|
| 9 | 99.2% | 95.8% | 99.8% | 99.6% |
| 10 | 99.7% | 90.6% | 100% | 99.0% |
| 12 | 98.7% | 79.7% | 99.6% | 96.2% |
| 16 | 95.1% | 57.0% | 99.2% | 90.4% |
| 24 | **84.1%** | **39.6%** | 96.3% | 78.3% |

자연문 OOD는 compact와 같은 값(GRU95.36%, RLT72.55%)이었다.

### 3.1 6000-step 탐색 (seed0만)

| 코어 | 2000 step OOD | 6000 step OOD | 6000 step OOD 답 | 6000 step 상태토큰 |
|---|---:|---:|---:|---:|
| GRU seed0 | 93.91% | **96.09%** | 96.56% | 99.14% |
| RLT seed0 | 72.50% | **72.03%** | 73.28% | 92.04% |

RLT는 긴 학습 도중 3000 step에서 OOD 생각 85.3%(답 87.2%)를 찍었다가
4000 step 이후 72%로 내려왔다. GRU는 완만하게 상승했다. 6000-step은 seed0 단일 실행이므로
이 경향을 일반화할 수 없다.

### 3.2 오류 위치 관찰 (seed0 OOD 상태 시퀀스)

- 두 코어 모두 학습 길이(1..8)를 넘는 지점에서 처음 틀리는 경우가 대부분.
  첫 오류 인덱스 최솟값은 8(8번째 연산 직후 상태).
- GRU의 첫 오류는 후반부(16·14·21·20·18 등)에 퍼져 있다. RLT는 9–16에서
  시작하는 경우가 많다.
- 엄격한 `verified`는 시작 상태부터 마지막까지 **모든** 상태가 맞아야 하므로,
  상태토큰 정확도가 93–99%여도 전체 시퀀스 성공률은 훨씬 낮아진다.

## 4. 해석

- **진짜로 까다로운 새 축을 얻었다.** 이전 네 과제는 모든 전이가 permutation
  이었지만, 여기서는 0 아래로 내려가거나 24를 넘으면 오류로 합쳐진다.
  추론코어가 단순 군 연산이 아니라 경계 조건과 흡수 상태를 학습해야 한다.
- “GRU가 모두 풀고 RLT가 못한다”는 단순 결론은 아니다. GRU는 95.4%로
  여전히 4.6% 오류가 있고, RLT는 ID 99.9%→OOD 72.6%로 큰 외삽 격차를 보인다.
  둘 다 “학습 길이 안에서는 잘하고 길이 밖에서는 약하다”는 공통 문제가 있다.
- number에서 RLT를 6000 steps로 늘리니 99%로 회복했지만, bracket에서는
  같은 처방이 통하지 않았다(seed0). **긴 학습이 항상 만능은 아니며,
  과제 난이도·구조에 따라 다르다.**
- 작업기억의 필수성을 보여주는 합성 과제지만, 상태가 부분 관측 불가능하거나
  무한 깊이인 진짜 스택은 아니다. 깊이 0..24 유한 상태 카운터다.
- 학습 파서는 아직 bracket에 붙이지 않았고, E6 빔 재정렬도 시험하지 않았다.

## 5. 한계

- 다섯 번째 합성 과제이고, 2000-step 3 seeds + seed0 6000-step 탐색뿐이다.
  시작 깊이 0..8·길이1..8 분포 하나이며 curriculum/길이 증강 실험은 없다.
- 천장이 아니므로 모델·예산 선택에 따라 결과가 달라질 수 있다. d_model,
  초기화, learning rate, curriculum 등 탐색은 하지 않았다.
- OOD 길이24는 max_pos32 안에 들어가지만, 학습에서 보지 못한 길이에 대한
  외삽이므로 위치 임베딩·어텐션의 분포 이동이 섞여 있다.
- E12는 정규식 지식 파서를 사용하며, 시작 깊이는 0..8만 train/eval에 등장.
  실제 스택 오토마타의 무한 깊이 일반화가 아니다.
- 오류 위치 분석은 seed0·OOD에 대한 기술적 관찰이며 통계 검정하지 않았다.
- E6 재정렬(빔 후 검증기 선택)로 bracket RLT 오류가 회복되는지, 긴 길이
  seed1·2의 6000-step이 비슷할지는 후속 실험이다.

## 6. 다음 라운드

1. E6 빔 재정렬을 bracket RLT와 number RLT 2000-step에 적용해 회복 가능성 측정.
2. 경계·길이 커리큘럼(예: 길이9–12 일부 train 포함)과 손실 가중으로 외삽 개선.
3. bracket용 학습 파서(짧은 어휘 2개라 쉽지만 표준 완전성 확인).
4. 오류 위치·경계 유형별 분석(깊이0/24 도달 여부), 작업기억 외부 모듈 가능성.

## 7. 재현 명령

```powershell
cd C:\looped

# GRU seed0 (RLT는 --core rlt --device cuda)
.venv-rocm\Scripts\python.exe -m hangul_core.train_color_core `
  --task bracket --knowledge knowledge\ko_bracket_v1.json `
  --core gru --steps 2000 --batch-size 256 --lr 1e-3 --weight-decay 0.01 `
  --warmup-frac 0.05 --seed 0 --eval-every 250 --log-every 400 `
  --eval-batch-size 256 --threads 1 --device cpu `
  --out results\hangul_core\e12_bracket\gru_seed0.json `
  --save-model results\hangul_core\e12_bracket\gru_seed0.pt

.venv-rocm\Scripts\python.exe -m hangul_core.analyze_core_experiments
.venv-rocm\Scripts\python.exe -m pytest -q
```

## 8. 산출물

| 내용 | 경로 |
|---|---|
| bracket 지식 팩 | `knowledge/ko_bracket_v1.json` |
| 데이터·샘플러 | `src/hangul_core/bracket_data.py` |
| 2000-step 원자료 | `results/hangul_core/e12_bracket/{gru,rlt}_seed{0,1,2}.json` |
| 6000-step 탐색 | `results/hangul_core/e12_bracket_long6000/{gru,rlt}_seed0_long6000.json` |
| 통합 요약 | `results/hangul_core/summary.json` (`groups.e12_bracket`, `groups.e12_bracket_long6000`) |
| 테스트 | `tests/test_hangul_core_bracket.py` + registry의 bracket 케이스, 전체 76 passed |
