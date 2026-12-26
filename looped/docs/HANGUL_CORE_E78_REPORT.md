# HANGUL-CORE E78: 소형 학습 한국어 표면 파서 vs E72 규칙 파서

작성일: 2026-12-26 (KST), 새 지침 Round 75

## 0. 한 줄 결과

외부 오픈 모델 없이 char BiGRU(24/48) 학습 tagger로 7상태 규칙 문장에서
family와 예시쌍/query 슬롯을 학습했다. 미학습 문형 OOD에서 **학습 parser
exact64.1% vs 규칙 baseline34.6%**로 이득. 그러나 E72 known 문형은
learned50% vs 규칙100%로 떨어져, **rule-first → learned fallback**
하이브리드가 OOD exact65.9%, coverage77.1%, E72 known100%를 동시에 달성.
learned fallback misroute는 total1.3%(커버1.7%), confidence0.8에서
별도 OOD misroute0.26%로 완화(대신 exact63.5%).

## 1. 최종 결과 (seed78)

| parser | set | coverage | exact accuracy | misroute(total) |
|---|---|---:|---:|---:|
| E72 rule baseline | E72 known 200 | 100% | 100% | 0% |
| learned | E72 known 200 | 50.0% | 50.0% | 0% |
| **rule→learned fallback** | E72 known 200 | **100%** | **100%** | 0% |
| E72 rule baseline | OOD unseen 384 | 44.5% | 34.6% | 0% |
| learned | OOD unseen 384 | 67.4% | **64.1%** | 3.1% |
| **rule→learned fallback** | OOD unseen 384 | **77.1%** | **65.9%** | 1.3% |

- learned OOD family accuracy 96.875%.
- OOD family별 learned exact: affine78.1, d731.25, program66.7, toolseq81.25.
- train exact78.75%(noise 있음), dev71.43%, family train/dev100%.
- training 80초(CPU), vocab133, 880 train /140 dev /384 OOD.
- 오라우팅률 정의: non-abstaining prediction의 family가 gold와 다른 비율.
  total 기준과 covered 기준 모두 결과에 기록.

### confidence threshold (독립 OOD seed7801, n384)

rule baseline exact33.3%, coverage41.7%, misroute0.

| threshold | coverage | exact | misroute(total) |
|---:|---:|---:|---:|
| 0.0 | 76.8% | 66.1% | 2.08% |
| 0.8 | 72.1% | 63.5% | 0.26% |
| 0.95 | 66.9% | 58.6% | 0% |

→ threshold0.8: 거의 이득 유지하며 misroute~8배 감소. 0.95: misroute0이지만
coverage/exact 하락. 이 threshold는 test 통계를 보고 고른 것이 아니라
dev/독립 진단이며 production 기본값으로 아직 통합하지 않음.

## 2. 모델·데이터

### learned_seven_state_parser.py

- `CharBiGRUTagger`: Embedding24 → BiGRU48 → tag head7 + family head4.
- tag: `O, B_BEFORE, I_BEFORE, B_AFTER, I_AFTER, B_QUERY, I_QUERY`.
- `_decode_tags`: B/I span을 상태 이름으로 복원; before/after 동수, query1,
  상태 이름 유효성 모두 통과해야 prediction. invalid→None(정직한 abstain).
- `LearnedSevenStateParser.predict(text, threshold=0.0)`:
  family softmax confidence와 char tag argmax를 사용.
- 외부 모델·외부 API 없음. checkpoint `summary.pt` 저장.

### 학습 데이터

- 4 family×(vocab phrase) 상태 이름: 숫자7(affine/program/toolseq), D7 7.
- family 표현 pool: 일차/선형/1차, 이동·반사/회전·반사/대칭 이동, 원자 연산/
  원자 프로그램/작은 프로그램, 도구 조합/도구 시퀀스/연산 조합/도구 순서 등.
- 17 pair form (`→`, `->`, `=>`, `⇒`, `에서 …로`, `다음에는`, `은 …가 돼요`,
  `일 때 …가 됩니다`, `는 …로 바뀐대요`, `가 …가 되고`, `가 …로 가고`,
  `가 …가 되더라고요`, `가 …가 되어요`, …).
- 14 query form (`질문: Q 다음은?`, `그럼 Q 다음은 무엇일까요?`,
  `Q는 뭐가 될까요?`, `Q는 어디로 갈까요?`, `Q일 때는요?`, `Q은?`,
  `먼저 질문할게요, Q 다음은?`, `그렇다면 Q은?`, `그러면 Q는?`, …).
- 7 wrapper(예시/문제/query-first/예시-예시/궁금해요/괄호/찾아 주세요),
  separator 6종, filler prefix5/suffix5.
- 띄어쓰기 랜덤 삭제 noise30%(train), 15%(dev), 25%(OOD).
- **테스트 8문형은 학습 template에서 exact match 금지**(`random_train_template`
  filter). train unique template875/880.

## 3. 실패 과정 (숨기지 않음)

### 1차 — placeholder 버그

template placeholder를 `«TERM»` guillemets로 써서 `string.Formatter`가
인식하지 못함. 모든 char tag가 O로 남아 train family accuracy0.25,
coverage0.0. → bug fix(`{TERM}`), 재학습.

### 2차 — 고정 8문형 과적합

fix 후 family100%, train exact89.8%, E72 known92%까지 갔으나
**OOD learned exact9.1%(coverage13.3%) vs rule33.9%**. 336/384가 decode
불가였고, 새 문형에서 BEFORE/AFTER/QUERY role tag가 체계적으로 혼동
(예: “A로 바뀐대요”의 AFTER를 BEFORE로, query를 BEFORE로). → 고정 문형
학습의 문맥 과적합으로 판단.

### 3차 — compositional training (최종)

문형 고정을 버리고 pair/query/wrapper/separator/filler를 무작위 조합해
880 예시로 재학습. OOD exact64.1%, coverage67.4%, family96.9%로 개선.
다만 raw learned는 E72 known50%로 rule100%를 못 따라가므로 **rule-first
fallback**을 채택(known 100% 유지, OOD coverage·exact 개선).

## 4. 한계

- learned parser는 실험 모듈이며 **Unified 대화 런타임에 아직 통합 전**.
- 학습 데이터는 합성 문형·조합 분포; 실제 사람의 자연스러운 자유 발화가 아님.
- vocab133은 train corpus에서 온 char라 OOD 희귀 한글은 UNK; filler 뜻 일반화
  아님. “미학습”은 정확한 8 test frame 미학습 + compositional 분포.
- train/dev exact<1: noise·라벨 희소 문맥 때문에 완벽 암기 아님.
- D7 exact31.25%로 numeric family보다 약함.
- fallback raw total misroute1.3% (rule baseline0%) → confidence0.8로 0.26%
  완화하나 exact/coverage 하락; production threshold 미확정.
- train 80초 CPU, hyperparameter exploration·seed variance 다중검증 없음.
- parser는 2예시(+query)만 지원; 1·3예시 데이터 미학습.
- rule baseline은E72 5문형에선 100%인 강한 known baseline이며 learned가
  known을 대체하지 못함.
- 전체159 tests.

## 5. 산출물

| 내용 | 경로 |
|---|---|
| learned parser model/decode | `src/hangul_core/learned_seven_state_parser.py` |
| E78 학습·평가 | `src/hangul_core/e78_learned_surface_eval.py` |
| E78 결과 | `results/hangul_core/e78_learned_surface/summary.json` |
| checkpoint | `results/hangul_core/e78_learned_surface/summary.pt` |
| threshold 결과 | `results/hangul_core/e78_learned_surface/threshold_summary.json` |
| threshold script | `src/hangul_core/e78_threshold_eval.py` |
| tests | `tests/test_hangul_core_learned_seven_state_parser.py` (전체159 passed) |
