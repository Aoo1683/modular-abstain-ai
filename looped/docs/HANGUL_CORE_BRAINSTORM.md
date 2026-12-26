# HANGUL-CORE: 한국어 사고 전용 모듈형 AI 브레인스토밍 및 v0 지도

작성일: 2026-12-26 (KST), 새 목표 Round 1  
상태: 설계 지도 + 첫 수직 슬라이스(E1) 구현 완료. 이 문서의 나머지 아이디어는
후속 라운드의 **탐색 후보**이며 이미 구현됐다고 주장하지 않는다.

## 0. 새 목표와 경계

목표는 사용자가 멈출 때까지 계속해서:

1. 번역이나 영어 중간 사고 없이 **한국어로 생각하고 한국어로 답하는 전용 모델**을
   폭넓게 브레인스토밍하고 제작한다.
2. 기존 모델과 별개로 **모듈화된 AI** — 추론코어, 지식계층, 기억, 검증, 언어
   표면 등이 분리된 구조 — 를 개발한다.

기존 `ecore_lite`의 RLT-LM·FFN 결과는 **참고 기준선**으로만 쓴다. 새 패키지
`src/hangul_core/`는 별도 코드·별도 체크포인트·별도 지식 팩을 사용하며, 기존
학습 가중치를 이어받지 않는다. 다만 데이터 생성기(`color_rewrite`)와 RLT-lite
블록 구현은 연구 자산으로 재사용한다.

**용어의 정직한 한계.** 현재 시스템은 `<생각>…</생각>` 안에 한국어 상태 이름을
생성하고, 영어 토큰이나 영어 CoT를 쓰지 않는다. 그러나 잠재 상태가 "주관적으로
한국어로 느껴지는가"는 조작적으로 측정할 수 없다. 우리는 “한국어 표면의 사고와
답을 만들고, 지식·규칙·표현을 한국어로 명시한다”는 공학적 의미로만 주장한다.

## 1. 직전 결과에서 얻은 설계 단서

기존 한국어 RLT-LM 파일럿(3 seeds)에서:

- ID 자유생성 완전정답은 RLT-lite **77.8%**, FFN 36.5%였다.
- OOD(길이 9·10·12·16) 자유생성 완전정답은 **둘 다 0%**였고, OOD
  교사강제 envelope+답 정확도도 0%였다.
- OOD 실패는 최종 답만의 문제가 아니었다. OOD 생각은 평균 12.75개 상태 중
  선두 1.2~1.4개만 맞았고, 정확한 상태 길이를 만든 비율도 4~12%였다.
- 토크나이저 비교에서는 BPE가 OOD 토큰 수를 가장 줄였지만, 그것만으로 OOD가
  열리지는 않았다.

**작업 가설:** 작은 모델 하나가 (a) 한국어 문장에서 규칙을 읽고, (b) 상태를
운반하고, (c) 생각·답 표면을 자율생성하는 세 일을 동시에 하다 보니, ID 암기
표면으로 빠르게 수렴하고 상태 알고리즘은 OOD로 전이되지 않았다. 세 일을
분리하면 각 계층을 따로 검증·교체·업데이트할 수 있고, 추론코어는 순수한
상태 전이에 집중할 수 있다.

## 2. 전체 모듈 지도

```text
             ┌────────────────── 한국어 입력 ──────────────────┐
             │                                                │
             ▼                                                │
  [표면·어휘 계층]  지식 팩의 한국어 별칭·상태 이름·문법 템플릿       │
             │  (결정론적 파서, 나중에는 학습 파서 + 지식 검색)       │
             ▼                                                │
  [지식 계층]  규칙·사실·전이표·증거·버전        [작업기억/에피소드]  │
             │  (JSON → SQLite/그래프로 확장)          ▲        │
             ▼                                         │        │
  [추론코어]  RLT-lite 상태코어 / GRU 상태코어 / …  ── 쓰기 ──┘        │
             │  심볼만 받아 상태 궤적을 계산                      │
             ▼                                                │
  [한국어 사고 실현기]  상태 id → <생각>…</생각><답>…</답>           │
             │                                                │
             ▼                                                │
  [검증기]  지식 규칙으로 생각 경로·답 독립 검사 ──────────────────────┘
```

각 경계는 데이터 계약으로 연결된다. v0에서:

- 지식/표면 계층: 한국어 prompt → `start_state_id`, `operation_ids`, 기대 상태 궤적
- 추론코어: 정수 `start_state`, `op_ids`, `lengths` → 각 단계 상태 로짓
- 실현기: 상태 id 궤적 → 한국어 `<생각>…</생각><답>…</답>`
- 검증기: prompt + 완성 → 형식/전이/답 독립 판정
- 오케스트레이터: 위 넷을 하나의 `answer(prompt)` 계약으로 조립

## 3. 폭넓은 아이디어 목록

아이디어는 회의적인 반증 질문과 함께 적는다. `P0`는 이번 라운드에 채택·구현,
`P1`은 다음 1~2라운드 후보, `P2`는 더 뒤 또는 보류, `기각`은 현재 증거로 제외.

### A. 추론코어

| ID | 아이디어 | 핵심·평가 포인트 | 상태 |
|---|---|---|---|
| C1 | **RLT-lite 심볼 상태코어** | 토큰 간 은닉 상태를 운반하되 입력을 지식층이 심볼로 접지. 이전 RLT-LM OOD 0의 원인이 언어생성 결합인지 시험. | **P0 구현** |
| C2 | **GRU 게이트 상태코어** | 가장 단순한 recurrent gated transition. 작은 상태공간에서 OOD가 쉬운지 비교 기준. | **P0 구현** |
| C3 | RLT-LM end-to-end | 이전 파일럿. 비교 기준선으로만 보존. | 기준선 |
| C4 | 슬롯/스택 작업기억 | 상태를 key-value 슬롯에 분리 저장. 다중 객체·다단계 추론에 필요. | P1 |
| C5 | 신경 연산자(neural operator) | 상태를 함수공간 원소로 보고 연산자를 합성. 복잡한 연속 상태 확장용. | P2 |
| C6 | 전문가 혼합 상태코어 | 색·산술·이동 등 규칙군별 작은 전문가와 라우터. 모듈형 지식층과 결합. | P1 |
| C7 | 적응적 계산/정지 | 쉬운 토큰은 1스텝, 어려운 토큰은 추가 루프. 깊이 루프를 난이도 적응형으로 재시도. | P2 |
| C8 | 다중 시간척도 상태 | 빠른 작업기억 + 느린 문맥 상태. 긴 한국어 문단 추적에 필요. | P1 |
| C9 | 인코더 깊이 루프 / weight-tied depth | 직전 3단계에서 depth 2/4가 OOD 이득 없음. encoder에도 확장할지는 별도 질문. | 기각(현 형태) |
| C10 | RLT+직접 야코비안 정규화 | 상태 야코비안 스펙트럼/노름 제어. “주입행렬”만 보는 이전 반증을 피해 실제 궤적 안정성 측정. | P1 |

### B. 지식 계층

| ID | 아이디어 | 핵심·평가 포인트 | 상태 |
|---|---|---|---|
| K1 | **JSON 지식 팩** | 상태 이름·규칙 표면형·전이표·표현 템플릿을 가중치 밖에 명시. | **P0 구현** |
| K2 | **증거 동반 규칙과 독립 검증기** | 정답을 계산한 지식 경로를 검증기가 재생. 코어 출력과 독립. | **P0 구현** |
| K3 | 한국어 별칭/형태 사전 | “다음 색/다음 색으로/다음” 등 표면 변형을 지식층에서 확장. | **P0 일부** |
| K4 | 지식 팩 버전 관리·표면 교체 | 상태 이름/템플릿을 바꿔도 같은 코어 체크포인트 사용. | **P0 일부** |
| K5 | 지식 그래프/SQLite 의미기억 | 규칙·사실·출처·버전을 쿼리 가능한 저장소로. | P1 |
| K6 | 검색 기반 지식 주입 | 한국어 질의로 지식 조각을 찾아 코어의 연산자 선택에 공급. | P1 |
| K7 | 증거·불확실성·충돌 표시 | 지식 팩에 provenance, 신뢰도, 모순 탐지. | P1 |
| K8 | 규칙 귀납 | 예시에서 한국어 규칙을 추론해 지식 팩 초안 작성. | P2 |
| K9 | 산술·단위·형태 지식 팩 | 수 읽기, 화폐/단위, 조사·불규칙 활용표. | P1 |

### C. 한국어 표면·토크나이저·실현

| ID | 아이디어 | 핵심·평가 포인트 | 상태 |
|---|---|---|---|
| L1 | 음절/자모/BPE 비교 | 이전 실측: 음절 87, 자모 57, BPE 457 vocab; BPE OOD 토큰 평균 201.6 vs 음절 329.6. | 이전 실험 |
| L2 | 자모 분해·조합 제약 | 초성/중성/종성 유효 조합 automaton으로 비한글 붕괴 방지. | P1 |
| L3 | 형태소 경계 인식 토크나이저 | 조사·어미를 별도 단위/특징으로 두어 상태 변화 토큰과 문법 토큰을 구분. | P1 |
| L4 | **한국어 사고 템플릿 문법** | `<생각>상태0→…</생각><답>…</답>`을 지식 팩 surface로 명시. | **P0 구현** |
| L5 | 학습 기반 한국어 실현기 | 상태 id를 자연스러운 한국어 문장으로; 템플릿의 한계를 넘기 위한 별도 모듈. | P1 |
| L6 | 한국어 수사·조사·어미 생성 | “세 번째”, “빨강이 아니라” 등 자연스러운 상태 서술. | P1 |
| L7 | 제약 디코딩 | 한국어 음절·문법·태그 유효성 automaton으로 자유생성 붕괴 방지. | P2 |
| L8 | 문서 수준 사고 | 문장 간 상태·주제·화자 추적을 위한 계층적 한국어 문맥 기억. | P2 |

### D. 학습·데이터·검증

| ID | 아이디어 | 핵심·평가 포인트 | 상태 |
|---|---|---|---|
| T1 | **단계별 상태 지도학습** | 각 연산 뒤 정답 상태를 모두 감독. OOD는 학습 길이 초과로 평가. | **P0 구현** |
| T2 | **합성 커리큘럼 + 예산 통제** | 무작위 연산열로 무한 데이터; 1500×64 통제 실험으로 데이터량 교란 축소. | **P0 구현** |
| T3 | 검증기 기반 후보 재정렬 | 여러 코어/샘플의 후보를 지식 검증기로 걸러 제출. 보상 해킹 아닌 추론시간 검증. | P1 |
| T4 | 반례·수정 데이터 | 검증 실패한 경로의 첫 오류 위치를 다음 학습 신호로. | P1 |
| T5 | 자기생성 데이터 루프 | 검증 통과한 자기 생성 한국어 사고를 재학습. n=작은 합성에서부터. | P2 |
| T6 | 모듈별 독립 업데이트 | 지식 팩만 갱신, 실현기만 갱신, 코어 동결 등 회귀 테스트 매트릭스. | P1 |
| T7 | 한국어 전용 데이터 오염 감사 | 영어 CoT·번역문·외부 대형 모델 증류가 들어가지 않았음을 manifest로 검증. | 상시 |

### E. 기억·도구·통합

| ID | 아이디어 | 핵심·평가 포인트 | 상태 |
|---|---|---|---|
| M1 | 작업기억(working memory) | 현재 과제의 상태·중간 결과를 별도 저장소/모듈로. | P1 |
| M2 | 에피소드 기억 | 대화·과제 이력과 재사용 가능한 해결 절차. | P2 |
| M3 | 의미기억(지식층)과 분리 | 고정 규칙 vs 학습된 경험을 다른 업데이트 주기로. | P0 개념 |
| M4 | 도구 호출(계산기·검증기) | 코어가 한국어 사고 중 도구를 호출하고 결과를 지식층으로 받음. | P1 |
| M5 | 라우터·오케스트레이터 | 쉬운 질문은 작은 코어, 어려우면 더 깊은 모듈/도구로. | P1 |
| M6 | 감사 로그·출처 추적 | 어떤 지식 팩 버전과 코어 seed가 답을 만들었는지 기록. | P1 |

### F. 평가와 반증

| ID | 질문 | 필요한 실험 |
|---|---|---|
| E1 | **모듈 분리만으로 OOD가 열리는가?** | 심볼 상태코어 ID/OOD; 원래 end-to-end와 비교. **이번 라운드 실행** |
| E2 | 이득이 데이터량 때문인가? | 이전과 같은 1500×64·같은 train 351 예시로 core만 학습(E1b). **이번 라운드 실행** |
| E3 | 지식층이 답을 몰래 주는가? | 추론 경로는 start/op ids만 받고 전이표를 조회하지 않음을 코드·테스트로 확인. 추론코어 제거 시 성능 붕괴 확인. |
| E4 | 표면만 바꿔도 같은 코어가 동작하나? | 상태 이름/템플릿 교체, 같은 체크포인트 재평가. |
| E5 | 자연문 한국어에서도 되나? | compact/natural 프롬프트 모두 같은 코어로 평가. **이번 라운드 일부** |
| E6 | 더 긴 길이·새 연산·새 과제로 되나? | 길이 24·32, box_move, 산술, 다중 상태. 후속 라운드 |
| E7 | “한국어로 생각”이 실제로 향상에 기여하나? | 한국어 사고 표면 vs 중립 기호/영어 표면 비교는 별도 윤리·설계 검토. 현재는 한국어 표면 사용 사실만 주장. |

## 4. 이번 라운드 선택: 가장 작은 수직 슬라이스

30개 후보 중 **K1(지식 팩)+K2(검증)+L4(사고 템플릿)+T1(과정 감독)+C1/C2(RLT/GRU
상태코어)+E1/E2/E5**를 먼저 구현했다. 이유:

1. 기존 OOD 0의 병목이 “언어생성과 상태계산의 결합”인지 가장 직접적으로
   반증/검증할 수 있다.
2. 각 모듈을 독립 테스트할 수 있고, 파서·실현기·검증기는 지식 팩 JSON을 바꿔
   코어 재학습 없이 표면을 바꿀 수 있다.
3. 신경코어는 파라미터 8만 개 규모라 한 라운드에서 3 seeds와 통제 실험까지
   반복 가능하다.
4. 실패해도 “어떤 모듈이 문제인가”를 분리해서 말할 수 있다.

이 선택은 다른 아이디어를 버리는 것이 아니다. 예를 들어 C4(슬롯기억)·K5(SQLite
지식그래프)·L5(학습 실현기)·T3(검증기 재정렬)·M1(작업기억)은 이 수직 슬라이스가
안정된 뒤 하나씩 꽂을 수 있는 다음 확장면이다.

## 5. 단계별 목표와 중단 기준

| 단계 | 목표 | 통과 기준 | 중단/수정 기준 |
|---|---|---|---|
| R1 (현재) | 색-상태 수직 슬라이스, 지식팩·상태코어·실현·검증 분리 | E1/E1b OOD 검증 정답이 기존 0%를 명확히 넘음 | OOD 미달이면 데이터·표현·코어 중 어디가 병목인지 분해 |
| R2 | `box_move`·간단한 산술/조건문 과제를 지식 팩 교체로 추가 | 새 과제에서도 ID/OOD·자연문 평가 | 과제별 하드코딩만 늘면 “범용 코어” 아님 |
| R3 | 한국어 표면 파서를 학습 모듈로 일부 대체 + 형태소/자모 제약 | 알려진 별칭 밖 자연문 한국어도 grounding | 파서 오류가 코어 오류와 분리 불가하면 보류 |
| R4 | 지식 그래프/의미기억과 학습 기억 업데이트 분리 | 지식 갱신이 코어 재학습 없이 반영, provenance | 검색이 정답을 누출하면 오라클 제거 평가 |
| R5 | 더 긴 문단·다중 상태·도구 호출 | 긴 OOD와 다단계 성공, 모듈별 ablation | 계산/노름 안정성 악화 시 해당 모듈 제거 |

## 6. 반증·위험 체크리스트

- **오라클 지식 누출:** 현재 지식 팩이 전이표를 갖는다. 그러나 추론 시 코어는
  `start_state_id`와 `operation_ids`만 받고 다음 상태를 지식팩에서 조회하지 않는다.
  정답 상태는 학습 표적 생성과 사후 검증에만 쓴다. 다음 라운드에서도 이 경계를
  테스트로 고정한다.
- **과제가 너무 작음:** 색 3개·순열 5개는 “한국어 사고”의 극히 작은 장난감이다.
  성공을 일반 추론 능력으로 일반화하지 않는다.
- **언어층을 사람이 대신함:** 현 파서는 정규식 기반 한국어 어휘 조회다. 모델이
  한국어를 이해했다는 증거가 아니다. 학습 파서/긴 문장은 후속 단계다.
- **영어 사고 혼입:** 코어 입력은 정수 id, 출력은 상태 로짓이다. 영어 토큰이나
  번역문을 쓰지 않는다. 한국어 표면은 지식 팩의 상태 이름·템플릿으로만 만든다.
- **계산 예산 과장:** E1 본실험은 이전보다 많은 합성 데이터를 쓴다. E1b는 이전과
  같은 1500×64·같은 train 예시 수로 통제한다. 그래도 완전한 인과 분해는 아니다.
- **“내적 언어” 주장 금지:** 잠재 상태가 한국어인지 검증할 방법이 없다. 우리가
  주장하는 것은 관찰 가능한 한국어 사고·답 표면과 한국어 지식·규칙의 명시성이다.

## 7. 첫 성과 한 줄 (상세 수치는 E1 보고서)

이번 라운드의 E1 수직 슬라이스는 위 지도에서 가장 중요한 질문 하나에 답했다.
**한국어 prompt를 외부 지식층으로 심볼화하고 상태 전이를 별도 코어에 맡기자,
기존 end-to-end RLT-LM이 0%였던 OOD 영역에서 RLT 상태코어 3 seeds 평균
94.3% 검증정답, GRU 상태코어 100% 검증정답을 얻었다.** 다음 라운드부터는 이
수직 슬라이스를 넓히는 일(과제·지식 팩·기억·학습 파서)을 이어간다.

**Round 2 업데이트.** 두 번째 과제 `box_move`(상태 6개·규칙 5개·질의 위치 3개)에
같은 GRU/RLT 코어 클래스를 연결하고 새 지식 팩 `knowledge/ko_box_v1.json`만
추가했다. E2 main 3 seeds에서 GRU OOD 검증정답 100%, RLT 97.22%를 얻었고,
예산 통제 E2b에서는 두 코어 모두 100%였다. 상세는
`docs/HANGUL_CORE_E2_REPORT.md`. 다음은 공통 TaskAdapter 정리, 병목 분해,
학습 한국어 파서·기억 계층 확장이다.

**Round 3 업데이트.** E3에서 같은 E1b 예산·모듈을 고정하고 손실 마스크만 최종
상태만 감독으로 바꾸자 두 코어 OOD 검증정답이 100%→0%로 무너졌다(과정 감독이
이 설정의 필요조건). E4에서 한국어 상태·물건 이름과 템플릿만 바꾼 새 지식
팩으로 같은 체크포인트 12개를 평가하자 모두 OOD 100%를 유지했고, 반대로 전이
규칙 의미를 +1 mod 3으로 바꾸면 검증정답 0/192였다. 상세는
`docs/HANGUL_CORE_E3_E4_REPORT.md`.

**Round 4 업데이트.** E5에서 정규식 별칭 표를 문자 CNN 5개(44,494 파라미터)의
학습 의미 분류기로 교체했다. 표준 자연문·축약문 ID/OOD 완전 파싱 100%,
고정 코어와의 통합 OOD 100%를 3 파서 seed에서 유지했다. 미학습 바꿔말하기
수작업 스트레스는 색 규칙 97.8%, 색 시작 83.3%, box 규칙 100%, box 질의
94.4%로 어미·동의어 변형과 seed 민감성을 드러냈다. 상세는
`docs/HANGUL_CORE_E5_REPORT.md`. 다음은 표면 변형 증강, 공통 TaskAdapter,
검증기 후보 재정렬·작업기억이다.

**Round 5 업데이트.** E6에서 RLT 상태코어의 per-step log-softmax 위에 빔 탐색
K·독립 검증기 사후 선택을 붙였다(후보 생성은 전이표 미사용). RLT OOD
검증정답은 color 94.27→97.74%, box 97.22→98.78%(K=256); K=16에서도
96.70%/98.09%. GRU는 이미 100%로 천장. 남은 오류는 gold 경로가 top-K에
없는 경우다. 상세는 `docs/HANGUL_CORE_E6_REPORT.md`.

**Round 6 업데이트.** 세 번째 지식 팩 `knowledge/ko_branch_v1.json`으로
(색, 문 열림/닫힘) 6상태의 조건 분기 상태기계를 추가했다. “열려 있을 때만
다음 색”, “닫혀 있을 때만 다음 색”, “열려 있을 때만 빨강↔파랑” 같은 조건
규칙을 포함한다. 기존 GRU/RLT 상태코어 클래스로 3 seeds 모두 ID 512·OOD
512 검증정답 100%, 자연문 prompt 100%였다. 상세는
`docs/HANGUL_CORE_E7_REPORT.md`. 다음은 공통 TaskAdapter, branch용 학습 파서,
조건 반사실·작업기억·산술 확장이다.

**Round 7 업데이트.** E8에서 branch의 `branch_start`·`branch_ops` 학습 파서
head(16,906 파라미터)를 추가했다. 3 seeds 모두 자연문·축약문 ID+OOD 1024예시
완전 파싱 100%, E7 seed0 코어와의 통합 OOD 100%. 문 상태만 뒤집은 반사실
72쌍에서 양쪽 검증 100%·gold가 다른 72쌍 모두 예측도 달랐다. 미학습 branch
바꿔말하기는 75%(12문장)로 조건 어휘 취약성을 보였다. `task_registry.py`로
세 과제의 체크포인트 재구성·평가 dispatch와 branch CLI를 연결했다. 상세는
`docs/HANGUL_CORE_E8_REPORT.md`.

**Round 8 업데이트.** 네 번째 지식 팩 `knowledge/ko_number_v1.json`으로
한국어 수 이름 10상태·mod 10 산술 5연산 `number_mod10`을 추가했다. 같은
2000×256 예산 3 seeds에서 GRU OOD 640예시(길이 9–24) 100%, RLT는 ID 99.54%
이지만 OOD 13.59%였다. RLT를 6000-step cosine으로 늘리자 99.01%로 회복하는
지연 일반화가 관찰됐다. 상세는 `docs/HANGUL_CORE_E9_REPORT.md`.

**Round 9 업데이트.** E10에서 color·box·branch 7-head 학습 파서를 표면 변형
증강으로 다시 학습했다. 표준 완전 파싱·GRU seed0 통합 OOD 100% 유지.
미학습 프로브: color 규칙 97.8→100%, color 시작 83.3→100%, box 질의
94.4→100%, branch 규칙 75→86.1%(seed별 91.7/83.3/83.3). branch는 아직
1–2개 오류가 남는다. 프로브가 작고 실패 유형을 본 뒤 증강을 설계한 같은
세트라는 한계가 있다. 상세는 `docs/HANGUL_CORE_E10_REPORT.md`.

**Round 10 업데이트.** E11에서 number_mod10에도 `number_start`(10-class)·
`number_ops`(5-class) 학습 파서 head(16,815 파라미터)를 붙였다. 자연문·축약문
ID+OOD 1152예시 완전 파싱 3 seeds 100%, E9 GRU seed0·장기 RLT seed0 통합
OOD 100%. 이제 네 과제 모두 학습 파서 계약을 쓴다. number의 미학습 바꿔말하기
스트레스는 아직 미평가다. 상세는 `docs/HANGUL_CORE_E11_REPORT.md`.

**Round 11 업데이트.** E12에서 다섯 번째 지식 팩 `knowledge/ko_bracket_v1.json`으로
괄호 깊이(0~24 + 흡수 오류 상태) 작업기억 과제를 추가했다. 비가역 경계
전이를 포함한 첫 과제다. 2000-step 3 seeds OOD 검증정답은 GRU
95.36±1.41%, RLT 72.55±1.95%로 **둘 다 100%에 실패**했다(길이24: 84.1%/39.6%).
seed0 6000-step도 GRU 96.09%, RLT 72.03%로 해결되지 않았다. 상세는
`docs/HANGUL_CORE_E12_REPORT.md`.

**Round 12 업데이트.** E13에서 다섯 과제 위에 제한 멀티턴 한국어 대화
프로토타입을 올렸다. 과제 자동 감지, 마지막 답·생각·검증 결과 기억,
“왜?”/“답만”/“다시 풀어줘”/“초기화”, 과제별 퀴즈 출제→답 채점→
“모르겠어” 공개, 범위 밖 거절. 스크립트 검사 65/65 통과. 의도 분류는
키워드, 응답은 템플릿인 결정론적 컨트롤러이며 학습 대화모델이 아니다.
상세는 `docs/HANGUL_CORE_E13_REPORT.md`.

**Round 13 업데이트.** E14에서 10개 대화 의도를 분류하는 문자 CNN
(14,098 파라미터)을 학습했다. held-out 82문장 83.3±0.7%(초기 68.3%,
키워드 기준선 29.3%), 새 probe 40문장 84.2±3.8%. 신뢰도≥0.55일 때 학습 의도를
우선하는 선택 통합에서 E13 65검사 유지, 키워드 못 잡는 11문장은 규칙
1/11→11/11. unsupported/correction/reset recall은 아직 52–70%로 약하다.
상세는 `docs/HANGUL_CORE_E14_REPORT.md`.

**Round 14 업데이트.** 새 “추론코어를 매우 강화해 다른 계층이 약해도 정보를
창발” 목표에 따라 E15를 수행했다. (a) core-only 평가: 전이표·검증기·파서 없이
시작/연산 id만 줄 때 color·box·branch·number는 seed0 100%, bracket은
GRU93.9%/RLT72.5%. 전이표를 +1 mod3으로 망가뜨려도 core-only는 100% 유지
(E4 검증기는 0/192). (b) bracket에서 GRU 88k→340k, RLT 84k→324k로 확장:
2 seeds OOD GRU95.31→97.97%, RLT71.56→86.41%. 아직 100%는 아니고
“없는 규칙을 새로 귀납”하는 단계는 다음 과제다. 상세는
`docs/HANGUL_CORE_E15_REPORT.md`.

**Round 15 업데이트.** E16에서 프롬프트에 연산 이름 없이 예시 2개만 주고
숨은 규칙을 추론하게 했다. 코어가 후보 5개 연산을 각각 시뮬레이션해 예시
로그확률로 고르고 새 질문에 적용한다. color60·number200예시에서 평가한
12 체크포인트 전부 규칙 식별·적용·답 100%(우연 20%). 후보는 학습한 다섯
연산에 한정된 latent rule selection이며 완전히 미학습인 규칙 귀납은 아직
아니다. 상세는 `docs/HANGUL_CORE_E16_REPORT.md`.

**Round 16 업데이트.** E17에서 모호/노이즈 예시를 시험했다. 예시1개면 일관
후보 집합이 항상 gold 포함(평균1.8개, posterior 0.5/0.5), 강제 top1 60%.
예시3개 중1개 오염 시 완전일치 후보0%, 최다일치 후보 집합 gold 포함100%
(평균1.8개), 강제 top1 60%. 불확실성을 인지해 후보 집합을 내는 추론이
필요하다. 상세는 `docs/HANGUL_CORE_E17_REPORT.md`.

**Round 17 업데이트.** “과추론 주의” 주의사항에 따라 E18 증거 게이트를
구현했다. 후보가 정확히 하나일 때만 답하고, 복수면 “예시를 하나 더”,
일치 후보가 없으면 “확정할 수 없습니다”로 보류. color 6 체크포인트에서
clean 2-demo 15/15 답(정답100%), 1-demo는 3/15만 답(나머지 보류),
오염 3-demo는 30/30 보류; 확신 오답 0%. 강제 top1의 40% 오류를 피했다.
상세는 `docs/HANGUL_CORE_E18_REPORT.md`.

**Round 18 업데이트.** E19에서 E18 증거 게이트를 대화 매니저에 연결했다.
모호한 1-demo 질문에는 후보 규칙과 판별 예시를 능동 질문하고, 사용자가
`파랑→노랑` 같은 예시를 보태면 문맥을 이어받아 규칙을 확정·질의 답을 냄.
모순 예시는 거부하고 이전 evidence 유지. 12/12 검사, 기존 E13 65/65 유지.
상세는 `docs/HANGUL_CORE_E19_REPORT.md`.

**Round 19 업데이트.** “과추론 주의는 무조건 금지가 아니라 필요하면 추론
단계를 늘려 정답에 창발적으로 접근” 지침에 따라 E20 적응형 빔 예산을
시험했다. bracket OOD에서 top-1 검증 실패 시 빔4→16→64→256, 통과 후보가
없으면 보류. base GRU95.36→96.82%, base RLT72.55→82.19%, wide
GRU97.97→98.52%, wide RLT86.41→91.56%로 답변(=검증정답)률 상승.
상세는 `docs/HANGUL_CORE_E20_REPORT.md`.

**Round 20 업데이트.** E21에서 검증기 없는 self-consistency를 bracket에서
평가했다. 빔 최종상태 marginal W4–256이 모두 top-1 답 정확도와 같았고
(base86.28%, wide93.36%, selected_top1_rate100%), 샘플링 다수결도 ±0.2%p
이내. 각 스텝 분포가 독립이라 추가 후보에 정답 선택 신호가 없기 때문.
E20 이득은 검증 신호에서 나왔음. 상세는 `docs/HANGUL_CORE_E21_REPORT.md`.

**Round 21 업데이트.** E22에서 4상태 순열 24개 중 16개만 train하고 8개를
통째로 held-out하는 예시 기반 규칙 귀납을 시도했다. tiny Transformer
68,420 파라미터, 3 seeds train100%, test 99.91%, 예시 밖 질문(소거 추론)
99.65%, 예시 안 질문100%. E16의 “알려진 연산 중 선택”을 넘어 미학습 규칙
자체를 예시로 적용한 첫 결과. 아직 추상 id·4상태·한국어 미연결.
상세는 `docs/HANGUL_CORE_E22_REPORT.md`.

**Round 22 업데이트.** E23·E24에서 순열 귀납을 5상태(120순열)로 키워
96 train·24 held-out, 3 seeds test100%(14,400예시/seed; 예시 밖 질문 소거도100%).
한국어 상태 이름(빨강·파랑·노랑·초록·보라)·예시/질문 템플릿·`<생각>/<답>`
wrapper를 연결해 14,400 한국어 held-out prompt end-to-end 100%, 토큰 왕복
파싱100%, 예시-only 국소 일관성100%. 생각 문장은 템플릿. 상세는
`docs/HANGUL_CORE_E23_E24_REPORT.md`.

**Round 23 업데이트.** E25에서 6상태 순열720개 중600 train·120 heldout으로
확장. 순열당(생략입력×질문)마다 예시순서1개를 샘플링해 train21,600·
test4,320, 69,190 파라미터 Transformer. 3 seeds 모두 test100%, 예시 밖
질문720개도100%. E23의 5상태 결과가 6상태에서도 유지됨. 상세는
`docs/HANGUL_CORE_E25_REPORT.md`.

**Round 24 업데이트.** E26에서 Z7 일차함수 49개 중37 train·12 held-out,
예시2개만 주는 더 어려운 귀납을 시험했다. 작은 Transformer는 held-out
31.39%(seed 30.95/30.61/32.60%), train~54%로 실패; 정확한 후보열거
해법은100%. E22–E25 성공이 순열·n−1예시 구조(조회/소거)에 크게 의존했음을
보여주는 부정적 결과. 상세는 `docs/HANGUL_CORE_E26_REPORT.md`.

**Round 25 업데이트.** E27에서 D₇ 이동·반사14함수(10 train·4 heldout)로
단순화해 시험. train100%×3이지만 heldout 91.24/38.86/59.18%(평균63.10%)
로 seed 편차 큼. 3seed softmax 앙상블84.18%, hard majority75.51%; 정확
후보열거는100%. 단순 함수족은 부분 학습되지만 안정적인 산술 귀납은 아직.
상세는 `docs/HANGUL_CORE_E27_REPORT.md`.

**Round 26 업데이트.** E28에서 누수 없는 D7→affine curriculum을 3 seeds로
시험. affine-train에 속한 D7 9함수로 pretrain 후 affine heldout40.70%
(D7 부분70.5%·비D7 19.4%; E26참고31.39%). 표준 affine fine-tune33.35%로
하락, D7 rehearsal50% fine-tune37.90%. 전이는 주로 D7 계열에 국한되고
seed 변동 큼; E26과 learning-rate schedule이 달라 엄밀한 비교 아님.
상세는 `docs/HANGUL_CORE_E28_REPORT.md`.

**Round 27 업데이트.** E29에서 D7 seed 불안정성 해소를 위해 Transformer
encoder dropout0.2를 2500 steps 3 seeds로 정식 시험. heldout72.87/33.84/
86.48%(평균64.40%) vs E27 63.10%, seed0하락·seed2상승, 평균 미미; train100%.
dropout은 seed 궤적만 바꾸고 안정화 못 함. 정규화만으로 부족. 전체99 tests.
상세는 `docs/HANGUL_CORE_E29_REPORT.md`.

**Round 28 업데이트.** E30 D7 안정성 감사: train10/test4 split3개×seeds0-2
9runs. 전체 평균69.64%, std22.95%p, min25.85%·max96.77%, split평균61.88/
59.86/87.19%. 부분 귀납 신호는 실재하지만 split·seed 민감; E27 평균63.1%도
일반적. dropout/number표상으로 안정화되지 않음. validation early stopping이
다음 과제. 상세는 `docs/HANGUL_CORE_E30_REPORT.md`.

**Round 29 업데이트.** E31에서 한국어 순열 표면을 n=6(하양)까지 일반화하고
KoreanInductionDialogue 추가. n5 14,400·n6 4,320 한국어 held-out surface
모두100%, n6 parser roundtrip100%, 대화 10/10(“왜?”, “답만”, “다시 풀어줘”,
“초기화”, 불일치 보류). 고정 템플릿 결정론 대화·생각문장 템플릿·통합매니저
미연결 한계. 전체101 tests. 상세는 `docs/HANGUL_CORE_E31_REPORT.md`.

**Round 30 업데이트.** E32에서 순열 국소 일관성을 부분 전단사 검사로 보강
(서로 다른 입력의 출력 중복 금지·n−1 covered·범위 등). n5/n6 각2,000 표본:
clean100%, 출력충돌 오염 100% 탐지, 대화 100% 보류. 한 출력을 미사용
출력으로 바꾼 일관된 다른 순열은 100% 통과하고 모델은 그 새 규칙에
100% 적응(원래 gold 기준58.45/66.30%), confidence~0.9999로 구분 불가.
로컬 게이트는 구조적 모순은 잡지만 일관된 거짓 전제는 못 잡음.
상세는 `docs/HANGUL_CORE_E32_REPORT.md`.

**Round 31 업데이트.** E33 부분 순열 증거: 질문 제외 n−2예시를 주면
일관된 순열 후보열거→가능한 답2개·질문 아닌 미관찰 상태를 probe로 질문.
n=5·n=6 각2,000 heldout 표본에서 초기 ambiguous100%, 후보답 평균2.0개,
1회 probe 후100% 유일 확정; 질문이 예시에 있으면 부분증거로도 즉시 확정100%;
충돌 오염100% inconsistent. 아직 대화 매니저 미통합, 기호적 후보열거.
전체104 tests. 상세는 `docs/HANGUL_CORE_E33_REPORT.md`.

**Round 32 업데이트.** E34에서 E33 부분증거를 KoreanInductionDialogue에
통합(상태 수 명시·pending_partial·probe 후속 관찰 파싱). n5/n6 각300표본:
n−2 예시→probe1회→답100%, n−3 예시→평균 probe2회·최대2→답100%; 질문
예시 포함 시 즉시 확정100%; 잘못된 후속 예시 거부·pending 유지 후 회복100%.
E31 완전증거 10/10 유지; 전체106 tests. 상세는 `docs/HANGUL_CORE_E34_REPORT.md`.

**Round 33 업데이트.** E35 통합 대화 라우터 UnifiedDialogueManager: 기존
LimitedDialogueManager(5과제·퀴즈·E19 유도)와 KoreanInductionDialogue
(n5/n6 완전·부분증거)를 한 진입점에서 결정론 라우팅. 검사13/13(후속 표면
유지, E19 오라우팅 방지, 통합 리셋·도움말). 학습 라우터 아님·고정 키워드
한계. 전체108 tests. 상세는 `docs/HANGUL_CORE_E35_REPORT.md`.

**Round 34 업데이트.** E36 D7 validation 함수 early stopping: E27 train10에서
이동1·반사1을 val로 떼어 train8/val2/test4. 250step마다 val평가·최고val
checkpoint 선택. 3 seeds 평균 val-selected test32.11% vs final33.73% vs
oracle33.90%(진단 전용). val-test snapshot 상관0.992였지만 선택 개선 없음;
train 함수감소로 E27과 절대비교 불가. 전체108 tests. 상세는
`docs/HANGUL_CORE_E36_REPORT.md`.

**Round 35 업데이트.** E37 seed 합의 게이트: E27 D7 3seed 저장 체크포인트로
D7 test1,176 사후분석. 2/3이상 동의 coverage74.23%·정확도91.29%; 3/3
동의 coverage26.28%·98.06%; 모두 불일치25.77%는 majority정확도30.03%로
보류 합리적. softmax ensemble84.18%, 전체 majority75.51%. n5/n6 3seed 모두
100%→gate 전부 수용. threshold 사후분석·단일split·보정보장 없음·seed3개.
전체109 tests. 상세는 `docs/HANGUL_CORE_E37_REPORT.md`.

**Round 36 업데이트.** E38 한국어 표현 변형 유연 파서: 화살표(→,->,=>,⇒),
문장형 “빨강은 파랑이 돼요”, 번호예시, 슬래시/세미콜론, 산문형 질문을
정규화해 기존 코어 토큰으로. n5/n6 각200표본×5템플릿 모두 파싱·토큰왕복·
대화정답100%; 통합 라우팅 산문형korean solved; 문장형 부분증거 ambiguous·
pending. 기존 E31·E34·E35 회귀유지. 정규식·수작업 템플릿 기반(학습파서 아님).
전체111 tests. 상세는 `docs/HANGUL_CORE_E38_REPORT.md`.

**Round 37 업데이트.** E39 D7 합의 게이트 3-split 재현(E30 split×3 seeds,
1500 steps). 개별평균69.64%, softmax86.71%. 2/3동의 coverage82.60%·
정확도91.58%; 3/3동의36.90%·98.05%; 모두불일치17.40%·majority~30.3%.
E37 gate 신호 재현. threshold 2/3는 E37 사후분석, 전부 동의도 오류 약2%
남음, runtime 미통합. 전체111 tests. 상세는 `docs/HANGUL_CORE_E39_REPORT.md`.

**Round 38 업데이트.** E40에서 통합 한국어 CLI(chat_cli) 추가·--demo 실행
성공(5과제·퀴즈·순열귀납·부분증거를 한 세션). E39 discovery split 제외한
새 두 split gate 재분석: 2/3동의 coverage87.41%·정확도92.09%, 3/3
42.52%·98.24%, 전체 majority85.25%. CLI는 seed0 체크포인트·결정론 라우터,
gate 오프라인·REPL 한계. 전체112 tests. 상세는 `docs/HANGUL_CORE_E40_REPORT.md`.

**Round 39 업데이트.** E41 사후분석: E39 discovery split에서 coverage≥70%
중 accuracy 최고 threshold 고르면2→나머지 두 split coverage87.41%·정확도92.09%.
E26 약한 affine3 seeds도 gate 유용: 3/3동의 coverage36.82%·정확도77.75%,
2/3 coverage78.63%·37.09%, 모두불일치21.37%·majority7.56%.
여전히 exact solver100%와 격차·사후분석·112 tests. 상세는
`docs/HANGUL_CORE_E41_REPORT.md`.

**Round 40 업데이트.** E42 wide 2층 D7 core(d128·8h·FFN256·269,191 params):
같은 split1500steps, seeds0-2 heldout62.33/63.18/83.08%=평균69.53% vs
base61.88%(+7.65pp), std20.95→9.59pp. seed0하락·seed1/2상승. wide gate
2/3 coverage87.41%·83.66%, 3/3 42.86%·97.02%. config에 n_heads/d_ff/n_layers
저장·복원 추가. 전체113 tests. 상세는 `docs/HANGUL_CORE_E42_REPORT.md`.

**Round 41 업데이트.** E43 wide D7 3-split 재현: E30 split27/28에도 동일
wide model(269k params,1500steps,3 seeds). wide split평균 69.53/79.20/
92.21% vs base61.88/59.86/87.19%; 9run평균80.31% vs69.64%(+10.67pp), std
22.95→15.30pp, 세 split 모두상승. wide gate2/3 coverage93.76%·92.22%,
3/3 57.03%·98.97%. 여전히 seed최저53.4%·100%아님. 전체114 tests.
상세는 `docs/HANGUL_CORE_E43_REPORT.md`.

**Round 42 업데이트.** E44 wide(269k)를 affine49함수에 적용(2500steps,
3 seeds): heldout28.51% vs tiny31.39%로 하락; train82.4–93.7%로 과적합.
wide gate3/3 coverage36.68%·71.72%(tiny gate77.75%보다 낮음). wide+dropout
seed0 30.2%도 이득없음. D7 wide 성공이 affine로 일반화되지 않음.
E44 전용테스트 없음·전체114 tests. 상세는 `docs/HANGUL_CORE_E44_REPORT.md`.

**Round 43 업데이트.** E45 affine 스케일 사다리: tiny69k31.39%→wide269k28.51%
→1.06M seed0탐색28.5%; 15배 스케일도 affine heldout 이득 없음, train만
55→79~94%로 과적합. 방법 은행: 후보열거2예시100%; 1예시면 평균6.232개 후보
→질문 아닌 probe1회 후100%(872 미관찰질문). 기호적 known-family search.
affine evidence 테스트추가·전체115 tests. 상세는 `docs/HANGUL_CORE_E45_REPORT.md`.

**Round 44 업데이트.** 새 지침 “헛소리 금지, 모를 때 모른다고”——E46에서
주 대화 검증 실패 시 답 후보 반환하던 것을 수정: `verification_failed`,
answer=None, ok=False, “검증 실패... 모르겠습니다”. 퀴즈는 검증 통과 예시만.
OOD 2,176예시 중 bracket 실패39개 모두 보류 확인; E13 65/65·E35 13/13 유지;
정직 보류 테스트1개 추가·전체116 tests. 상세는
`docs/HANGUL_CORE_E46_REPORT.md`.

**Round 45 업데이트.** E47 affine 방법 은행을 한국어 대화로 연결:
AffineInductionDialogue(영·일·이·삼·사·오·육, “일차 규칙” prompt).
2예시 heldout3,528 전부정답100%; 1예시1,000 중141 즉시(관측질문),
859 ambiguous→probe1회→859정답100%; 모순 affine_inconsistent/answerNone.
Unified 라우터·도움말·초기화 연결(세 대화). 기호적 후보열거이지 neural개선
아님. 테스트2개추가·전체118 tests. 상세는 `docs/HANGUL_CORE_E47_REPORT.md`.

**Round 46 업데이트.** E48 D7 wide 3seed 합의 게이트를 한국어 대화 runtime으로:
DihedralConsensusDialogue(해·달·별·구름·비·눈·바람). threshold2: E27 test1176
중1028답변(87.41%)·정확도83.66%, 보류148; threshold3:504(42.86%)·97.02%,
보류672. 1예시 d7_insufficient·answerNone. 2/3 동의 accepted도168오답.
Unified/CLI 미연결. 테스트2개추가·전체120 tests. 상세는
`docs/HANGUL_CORE_E48_REPORT.md`.

**Round 47 업데이트.** E49 D7 대화에 2단계 추론: 합의 약함/불일치 시 D7
후보열거로 검증·교정. 1176 test 모두 답변·정답100%(consensus_solved860·
verified_solved316; E48 threshold2의168오답+148보류 해결). D7 prompt를
Unified 라우터·CLI 연결; “왜?” 후속·도움말·초기화. 후보열거 known-family
가정의 정답보장이며 neural 일반추론 아님. 테스트2개 추가·전체122 tests.
상세는 `docs/HANGUL_CORE_E49_REPORT.md`.

**Round 48 업데이트.** E50 외부 도구 호출 프로토콜: ToolCall/ToolRegistry/
exact_task_solver. 통합대화 main에서 verification_failed 나오면 ToolCall 생성→
도구 실행→tool_answer. 다섯과제 도구직접100/100; OOD 검증실패39개 모두
tool_answer·정답39/39. 정책은 결정론적, 도구1개, neural 도구선택 학습 아님.
테스트2개추가·전체124 tests. 상세는 `docs/HANGUL_CORE_E50_REPORT.md`.

**Round 49 업데이트.** E51 D7 1예시 부분증거: 14함수 후보열거→이동/반사
후보답2개·질문 관찰시168/168 즉시정답; 미관찰1008은 probe1회 후
1008/1008 정답. 통합 라우터 pending D7 후속·answerNone 보류 유지.
E48/E49 d7_insufficient 한계 해소. 전체124 tests(기존 테스트 갱신).
상세는 `docs/HANGUL_CORE_E51_REPORT.md`.

**Round 50 업데이트.** E52 ToolRegistry 4도구(exact_task_solver·affine/
dihedral/permutation_candidate_search)+ToolSelector(kind→ToolCall) 고정매핑.
Unified E50 escalation도 selector 경유. 200표본씩 각 도구가 후보/status 반환,
probe후 affine/D7/permutation 모두200/200 정답. selector는 학습router아니고
대화내부 후보열거는 아직 registry 미경유. 테스트1개추가·전체125 tests.
상세는 `docs/HANGUL_CORE_E52_REPORT.md`.

**Round 51 업데이트.** E53 tool trace 투명화: Unified.tool_events에 task/
call/result/next_intent 기록, CLI가 “도구 호출: {JSON}” 출력, 초기화시
events 비움. 실제 bracket 검증실패 사례에서 tool_answer·event1·CLI출력 확인.
affine/D7 내부 후보열거는 아직 ToolRegistry 미경유. 테스트1개추가·전체126
tests. 상세는 `docs/HANGUL_CORE_E53_REPORT.md`.

**Round 52 업데이트.** E54 affine/D7 대화 후보열거도 ToolRegistry 경유로 통일:
후보 도구 details에 candidate_functions 추가; affine/dialogue tools 주입,
Unified trace 채택. affine_solved 육 tool event affine_candidate_search;
d7_consensus_solved 달 event dihedral_candidate_search; U.tool_events 2.
전체127 tests. n5/n6 부분증거는 아직 direct. 상세는
`docs/HANGUL_CORE_E54_REPORT.md`.

**Round 53 업데이트.** E55 n5/n6 부분 순열 대화도 permutation_candidate_search
registry 경유. n5/n6 각200표본 ambiguous→tool→probe→solved correct200/200.
Korean.tool_events 초기+후속 1,200건(E56 trace 병합 후), Unified adoption.
E56에서 full-evidence neural도 candidate verification·fallback. 전체130 tests.
상세는 `docs/HANGUL_CORE_E55_REPORT.md`, `docs/HANGUL_CORE_E56_REPORT.md`.

**Round 54 업데이트.** E56 full-evidence 순열 신경답도 permutation_candidate_
search로 검증. n5·n6 각200 full 표본 solved·correct200/200, verification
event 각1. 가짜 신경 ok=False·ok=True 오답 주입 모두 후보열거로 정답(파랑)
회복. Unified trace가 대화의 새 tool event 전부 누적 병합(800→1,200 정정).
테스트2개 추가·전체130 tests. 상세는 `docs/HANGUL_CORE_E56_REPORT.md`.

**Round 55 업데이트.** E57 main 신경답도 exact_task_solver 교차검증:
cross_verify_main 기본 True, main solve마다 verification event
(solve_cross_verified). OOD 2,176/2,176 정답, 2,137 solve 일치,
39 tool_answer, verified_correction 자연발생0·합성테스트 통과. 전체131 tests.
상세는 `docs/HANGUL_CORE_E57_REPORT.md`.

**Round 56 업데이트.** 새 지침(반증 우선·원자 프로그램) 시작. E58
AtomicProgramInducer: Z7 atom21(add/mul/sq/조건분기) 깊이≤3 합성 1,900함수
(affine49+비affine1851). 700 비-affine 타깃 초기2예시: passive0/700;
budget1 active20<random33/fixed27; budget2 active290>257/234; budget3
active424>409/397; budget4 모두513/700 포화, 남은187 정직보류(질문상태
제외 관찰로 구분불가). 수동 affine기준선은 성공242·오답458·보류0.
active는 조건부채택(전면우월 기각); offline 모듈, 대화/tool승격 미연결.
테스트3개 추가·전체134 tests. 상세는 `docs/HANGUL_CORE_E58_REPORT.md`.

**Round 57 업데이트.** E59 발명 프로그램 가설 임시 도구 승격:
ProgramToolPromoter.register unique491 tool(7입력검증3437/3437 정답).
hard248 add3∘f 타깃 승격atom 깊이2 248/248 재발견, 평균공간258 vs 깊이4
13927(약54×); demotion 확인. Unified 대화/trace 연결 아직 없음.
테스트2개 추가·전체136 tests. 상세는 `docs/HANGUL_CORE_E59_REPORT.md`.

**Round 58 업데이트.** E60 원자 프로그램 가설귀납을 Unified 대화·trace에
연결: “원자 규칙” prompt, program_ambiguous→판별probe→program_solved/abstain,
unique491 induced_rule_N 승격, “그 규칙으로 X” 후속 도구호출40/40.
700타깃 solved513·abstain187, trace 질문제안2066·승격491·적용40.
초기화시 승격도구 demote·trace clear. 테스트2개 추가·전체138 tests.
상세는 `docs/HANGUL_CORE_E60_REPORT.md`.

**부가 요청 업데이트.** 실시간 CUI 대시보드 `hangul_core.live_lab`
(`hangul_live_lab.cmd` 런처) 추가: E60 원자 프로그램 대화를 실제로
재실행하며 진행률·solved/abstain/promoted/probes/applied·최근 타깃·
trace 카운터를 rich Live로 갱신. `--limit`, `--pace`, `--snapshot`,
`--no-screen`. 시각화용 재실행이며 공식 결과 JSON과 별개. 테스트2개 추가·
전체140 tests. 상세는 `docs/HANGUL_CORE_LIVE_LAB.md`.

**Round 59 업데이트.** E61 자율 도구 시퀀스 조합 최소 구현:
5 unary 도구 registry, 미학습 합성타깃74개(단일도구0/74). depth≤3 탐색+
3예시 검증→62/74 성공·오답0·보류12. naive/prefix/memo 모두 성공률 동일;
성공률 이득 없음. memo 캐시로 평균 호출1295.93→105.58(12.3×) 비용 감소만
조건부 인정. Unified/trace 미연결. 테스트2개 추가·전체142 tests.
상세는 `docs/HANGUL_CORE_E61_REPORT.md`.

**Round 60 업데이트.** E62 도구 시퀀스 조합을 Unified 대화에 연결:
“도구 조합 규칙” prompt, tool_sequence_ambiguous→판별 probe→solved.
E61 passive62/74 → probe12회로 12/12 해소 → 최종74/74 정답.
trace tool_sequence_solve86·probe제안12. 자체 unary registry 사용,
개별 seq_* ToolCall trace는 아직 aggregate event만. 테스트1개 추가·
전체143 tests. 상세는 `docs/HANGUL_CORE_E62_REPORT.md`.

**Round 61 업데이트.** E63 능동 probe 정책 기준선: 12 모호 타깃에서 1회
질문 active12/12·fixed10/12·random100seed평균9.62/12; 예산4 모두12/12,
총질문 active12·fixed14·random14.38. E64 발명 원자규칙3개를 ToolRegistry
→toolseq catalog 결합: 새 합성35개에서 발명포함 depth2 21성공·오답0·보류14,
기본 depth3 11정답·3오답·21보류. 성공률/오답 모두 대폭 개선. 테스트 수143
유지(평가 스크립트2개 추가). 상세는 `docs/HANGUL_CORE_E63_REPORT.md`,
`docs/HANGUL_CORE_E64_REPORT.md`.

**Round 62 업데이트.** E65 E64 발명 도구 catalog에 active probe 적용:
초기21/35 → ambiguous14 → active로13추가 해결→최종34/35, 1보류.
probe25회(최대3); 초기 ambiguous 1회성공 active6·fixed5·random3.
ToolSequenceDialogue가 custom registry/tool_names/max_depth를 받도록 일반화.
테스트1개 추가·전체144 tests. 상세는 `docs/HANGUL_CORE_E65_REPORT.md`.

**Round 63 업데이트.** E66 예산제한 자기문답 루프(기본 도구시퀀스→원자
프로그램→발명도구 확장 시퀀스, max3): E61 ambiguous12에서 내부해결0,
질문12→12로 감소없음, 비용증가(atomic1900가설검사×12 등). 대안 확장
catalog의 “유일답”은 4정답5오답이라 채택하지 않음. union-consensus 규칙으로
안전성 유지. 질문 감소 기준 **기각**. 테스트2개 추가·전체146 tests.
상세는 `docs/HANGUL_CORE_E66_REPORT.md`.

**Round 64 업데이트.** E67 혼합 과제(원자 프로그램 계열 200개) 자기문답 평가:
single-seq+immediate-question 기준선 정답51·오답52·질문10(ambiguous만
probe) vs union 자기문답 질문전 정답7·needs_probe193·오답0.
질문 감소·성공 기준 모두 기각, union은 오답 차단 안전성만. 다른 방법
가설군 union은 새 정보 없음. 전체146 tests 유지. 상세는
`docs/HANGUL_CORE_E67_REPORT.md`.

**Round 65 업데이트.** E68 정보 있는 도구 자기문답 양성 사례: OOD2,176
전체에서 main직접2,137, 검증실패39는 exact_task_solver 내부 하위질문→
39/39 정답·오답0·무응답0. 실패당 tool event1.0, 사용자 질문39→0(39절감),
전체 OOD 1.63초. E66/E67(정보 없는 재계산은 질문감소0)과 대조적으로
정보이득 있는 내부 도구가 자기문답의 필요조건임을 확인. 전체146 tests 유지.
상세는 `docs/HANGUL_CORE_E68_REPORT.md`.

**Round 66 업데이트.** E69 정보도구 자기문답을 Unified 런타임에 정식 통합:
verification_failed→MethodOutcome(exact_task_solver,decided)→
BudgetedSelfQuestioningLoop(max_steps1)→solved. u.last_self_question 기록.
OOD2176: solve2137, tool_answer39; loop_solved39·correct39·one_step39·
exact_solver_method39·singleton_termination39. 응답에 “스스로 하위 질문”
문구. 기존 test assertion 추가, 전체146 tests. 상세 E69_REPORT.

**Round 67 업데이트.** E70 다섯과제 OOD 2,176개에 검증실패 합성주입:
모두 tool_answer·정답2,176/2,176·loop_solved2,176·1step2,176·
exact_task_solver2,176. latency median0.0191ms·p950.0307ms·max0.3384ms
(함수호출만). 자연실패는 bracket39뿐. 새 테스트1개 추가·전체147 tests.
상세 E70_REPORT.

**Round 68 업데이트.** E71 정보도구 장애 시 fail-closed: 자연 검증실패39에서
exact_task_solver handler를 outage 시뮬레이션 → 모두 tool_failed·answerNone·
오답0, last_self_question needs_probe·no_surviving_hypotheses·attempts1
(inconsistent). 복구 후 tool_answer 정답. fail-closed 테스트1개 추가·
전체148 tests. 상세 E71_REPORT.

**Round 69 업데이트.** E72 자연어 확장: 7상태 규칙군 affine·D7·원자
프로그램·도구 조합에 E38식 한국어 변형 5문형(arrow·sentence·numbered·prose
등) front-end 추가. 4family×20×5 roundtrip 400/400, Unified route20/20,
affine/D7/toolseq 변형 정답5/5씩, program은 정상 ambiguous진입5/5.
한글 경계·조사 guard로 일차/이동/반사 오인 방지. 테스트2개 추가·전체150 tests.
상세 E72_REPORT.

**Round 70 업데이트.** E73 family 감지 특정문구화: loose substring 오탐5→0,
family 혼합 prompt12/12 clarify_rule_family·answerNone, 단일 family route4/4,
E72 regression 400/400·20/20. “일차적으로”·“원자 단위 규칙” 등 일반문장
오인 방지. 테스트2개 추가·전체152 tests. 상세 E73_REPORT.

**Round 71 업데이트.** E74 clarify 후속 대화: pending_clarification에 원문/
후보 family 저장 → 사용자가 “일차함수”·“도구 조합” 등 label 답 → 원문을
그 family로 재해석해 대화 재개. 12/12 재개, 기대답9/9. 부수 버그:
“이 규칙은 … 일 수도” 꼬리문의 이/일이 query로 오인 → “state 다음” 우선
추출로 수정·회귀 테스트. 전체154 tests. 상세 E74_REPORT.

**Round 72 업데이트.** E75 tool_failed 복구 경로: 자연검증실패39에 대안 질문
(probe)·복구 경로3개·pending_recovery39/39, “다시 시도” 재호출로
tool_answer 정답39/39. 성공 시 pending clear. 침묵 대신 확인질문+복구 선택지.
새 테스트1개 추가·전체155 tests. 상세 E75_REPORT.

**Round 73 업데이트.** E76 단일 도구함: ToolRegistry.merge 추가, seq_* 5도구를
메인 registry로 병합(total9). toolseq.registry/composer·affine·D7·korean·
program·promoter 모두 same object. seq_add1 메인호출·toolseq 대화 정답 확인.
새 테스트1개·전체156 tests. trace schema·latency 통일은 다음. 상세 E76_REPORT.

**Round 74 업데이트.** E77 공통 trace + latency: ToolRegistry.call에
call_history(perf_counter, latency_ms), Unified wrapper가 tool_call/
probe_proposal/promotion/failure/analysis 공통 필드(seq,turn,kind,source,
name,status,latency_ms,cost_units,details) 기록. 9/9 required, 4종 kind,
registry latency median0.0061ms. 테스트1개·전체157 tests. 상세 E77_REPORT.

**Round 75 업데이트.** E78 학습표면이해: char BiGRU24/48 tagger+
family head, 880 compositional train, 8 held-out frames 384 OOD.
learned exact64.1% vs rule34.6%; rule-first→learned fallback65.9%·
coverage77.1%·E72 known100% 유지. fallback misroute1.3%→threshold0.8
0.26%(exact63.5%). 1차 placeholder버그·2차 고정문형 과적합(9.1%) 실패
기록 후 3차 compositional 성공. 테스트2개·전체159 tests. 상세 E78_REPORT.
