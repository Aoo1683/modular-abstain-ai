# HANGUL-CORE E14: 학습 기반 한국어 대화 의도 분류기

작성일: 2026-12-26 (KST), 새 목표 Round 13

## 0. 한 줄 결과

E13의 키워드 기반 의도 라우팅을 보강할 **문자 CNN 대화 의도 분류기**를 학습했다.
10개 의도(explain/repeat_answer/repeat_problem/new_quiz/reset/help/greeting/
list_tasks/correction/unsupported)를 274개 train 발화에서 배우고, 별도
바꿔말하기 82문장으로 평가했다.

- 초기 train 200문장 모델: held-out **68.3 ± 2.1%**
- train 74문장 추가 후(274): held-out **83.3 ± 0.7%**
- 추가로 작성한 probe 40문장: **84.2 ± 3.8%** (seed별 85.0 / 80.0 / 87.5%)
- 같은 held-out에서 키워드 규칙 단독 정확도 **29.3%** (규칙이 어떤 의도를 반환한
  비율 34.1%, 나머지는 unknown)
- 분류기를 대화 매니저에 선택 연결(신뢰도≥0.55이면 학습 의도 우선, 아니면
  기존 키워드 규칙)하자 E13 스크립트 65/65 검사 유지.
- 키워드가 못 잡는 새 바꿔말하기 11개에서 **규칙 단독 1/11 → 학습+규칙 11/11**.

단, 83–84%는 여전히 실사용 대화 라우터로 부족하다. 이번 결과는 **의도 분류를
학습으로 대체할 수 있다는 첫 증거**이지 완성된 대화 AI가 아니다.

## 1. 구성

`src/hangul_core/dialogue_intents.py`:

- 10개 의도와 손으로 작성한 train/held-out/probe 발화
  (`TRAIN_UTTERANCES`, `HELD_OUT_UTTERANCES`, `PROBE_UTTERANCES`).
- `DialogueIntentClassifier`: 기존 `CharPhraseClassifier` 문자 CNN(embed 24,
  kernel2/3/4, filter32, dropout0.1) 재사용, **14,098 파라미터**, train-only
  문자 vocab 255개.
- `keyword_intent(text)`: E13 규칙과 같은 순서의 키워드 기준선.
- 세 데이터셋 문자열은 정확히 겹치지 않도록 import 시 단언.

`src/hangul_core/train_dialogue_intent.py`:

- 각 시드 800 steps × batch64, AdamW lr1e-3, seeds0·1·2.
- 초기 train 200문장 → 68.3%에서, 첫 held-out 오류 군집을 본 뒤 train에만
  동의/문형 변형 74문장을 추가해 274문장으로 재학습 → 83.3%.
- 그 뒤 새 40문장 probe를 작성했고 **추가 train/하이퍼파라미터 선택에는
  사용하지 않았다**. 단 probe도 첫 held-out 오류 분석을 본 뒤 저자가 쓴
  것이므로 완전히 독립적인 최종 테스트는 아니다.

## 2. 결과

| 평가 | 초기 train200 | train274 | 키워드 규칙 |
|---|---:|---:|---:|
| held-out 82문장 | 68.3 ± 2.1% | **83.3 ± 0.7%** | 29.3% (coverage 34.1%) |
| 새 probe 40문장 | — | **84.2 ± 3.8%** | — |

train274 seed별 held-out: seed0 82.9%, seed1 82.9%, seed2 84.1%.
train274 seed별 probe: 85.0%, 80.0%, 87.5%.
training accuracy는 세 seeds 모두 100%다(과적합 가능성 있음).

### 의도별 held-out recall (train274, 3 seeds 평균)

| 의도 | recall |
|---|---:|
| repeat_problem | 100% |
| repeat_answer | 95.8% |
| new_quiz | 95.8% |
| list_tasks | 95.8% |
| help | 91.7% |
| greeting | 91.7% |
| explain | 79.2% |
| correction | 70.4% |
| reset | 66.7% |
| unsupported | 51.9% |

`unsupported`(날씨·추천·잡담)이 가장 약하다. 범위 밖 발화를 "도움말/과제 목록"
등으로 오분류하면 잘못된 안내를 할 수 있으므로 실사용에선 안전 문제가 된다.

### 통합

`LimitedDialogueManager`는 optional `intent_classifier`와 `intent_threshold=0.55`를
받는다.

- 분류 신뢰도가 0.55 이상이면 **학습 의도 우선**.
- 신뢰도가 낮거나 분류기가 없으면 기존 키워드 규칙으로 fallback.
- 펜딩 퀴즈가 있을 때 “모르겠어/힌트”류는 **분류기보다 먼저** 퀴즈 공개
  문맥으로 처리한다(학습 의도가 `help` 등으로 가로채는 E13 회귀를 발견·수정).

평가:

- E13 스크립트 65검사: **규칙 단독 65/65, 학습+규칙 65/65**.
- 키워드로 못 잡는 새 hold-out 바꿔말하기 11개에 대해:
  **규칙 단독 1/11 → 학습+규칙 11/11**.
  - “그렇게 된 까닭이 있어?” → explain
  - “결론만 딱 말해 줘” → repeat_answer
  - “그 문제 하나 더 다시해 줄래?” → resolve (규칙은 잘못 ‘quiz’)
  - “이번엔 어떤 문제 줄 거야?” → quiz
  - “이 대화 다 잊어줘” → reset
  - “오답이라고 생각해” → correction_query
  - “쓰는 방법 간단히 알려 줘” → help
  - “과제는 총 몇 종류야?” → list_tasks
  - “어서 와” → greeting
- 위 11개는 classifier seed0·threshold0.55 기준이며 seed1·2와 전체 held-out
  통합 성능을 측정한 것은 아니다.

## 3. 한계와 해석

- 84%는 대화 라우팅으로 충분하지 않다. 문장 하나가 틀리면 의도에 따라 전혀
  다른 동작을 할 수 있다(예: unsupported→list_tasks).
- 데이터는 저자가 쓴 소규모 한국어 발화 396문장(train274+heldout82+probe40)이며
  자연 대화 코퍼스가 아니다.
- train 274는 held-out 오류를 본 뒤 추가했고, probe 40도 그 이후 작성이다.
  따라서 84%는 낙관적 선택 편향이 섞일 수 있다.
- **학습된 부분은 의도 분류 하나뿐이다.** 과제 파서·추론코어·실현기·검증기는
  그대로이고, 응답 문장 템플릿과 대화 상태 저장도 여전히 결정론적이다.
- 장기 기억·주제 유지·거절 정책·사용자 정정의 실제 재계산은 없다.
- 통합은 seed0 분류기·threshold0.55·11문장·E13 고정 시나리오에 한정된다.
- 키워드 baseline은 일부러 E13 규칙을 그대로 사용해 coverage가 낮다. 실제
  관리자는 규칙 실패 시 unsupported 응답으로 떨어지므로 이 baseline은
  최종 응답 정확도를 완전히 대변하지 않는다.

## 4. 다음 라운드

1. 대화 의도 데이터 확장과 held-out 최종 테스트 분리(개발 세트와 비공개 최종
   세트), confusion이 큰 unsupported/correction/reset 보강.
2. **부분 정정 해석**: “시작이 아니라 파랑이야” 같은 말을 구조화해 현재 문제를
   편집·재검증.
3. 응답 템플릿을 넘어 learned Korean response realizer(또는 작은 seq2seq) 시도.
4. 작업기억/장기 대화 메모리와 E6 재정렬·길이 커리큘럼도 병행.

## 5. 재현 명령

```powershell
cd C:\looped

.venv-rocm\Scripts\python.exe -m hangul_core.train_dialogue_intent `
  --steps 800 --batch-size 64 --lr 1e-3 --seed 0 --device cpu --threads 1 `
  --out-dir results\hangul_core\e14_intent_classifier_aug_seed0

.venv-rocm\Scripts\python.exe -m hangul_core.analyze_dialogue_intent
.venv-rocm\Scripts\python.exe -m hangul_core.e14_intent_integration_eval
.venv-rocm\Scripts\python.exe -m hangul_core.e13_dialogue_eval `
  --intent-classifier results\hangul_core\e14_intent_classifier_aug_seed0\classifier.pt `
  --out-dir results\hangul_core\e13_dialogue_with_intent
.venv-rocm\Scripts\python.exe -m pytest -q
```

## 6. 산출물

| 내용 | 경로 |
|---|---|
| 의도 데이터·분류기 | `src/hangul_core/dialogue_intents.py` |
| 학습 스크립트 | `src/hangul_core/train_dialogue_intent.py` |
| 초기 train200 모델 | `results/hangul_core/e14_intent_classifier_seed{0,1,2}/` |
| train274 모델 | `results/hangul_core/e14_intent_classifier_aug_seed{0,1,2}/` |
| 통합 집계 | `results/hangul_core/e14_intent_classifier_aggregate.json` |
| 통합 11문장 비교 | `results/hangul_core/e14_intent_integration.json` |
| E13+분류기 요약 | `results/hangul_core/e13_dialogue_with_intent/summary.json` |
| 테스트 | `tests/test_hangul_core_dialogue_intents.py` (전체 85 passed) |

