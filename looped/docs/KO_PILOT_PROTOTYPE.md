# KO 파일럿 프로토타입: 한국어 토크나이저 3종과 합성 상태 추적 과제

작성일: 2026-12-26. Phase 2의 **데이터 + 토크나이저 프로토타입**만 구현한 문서다.
모델·학습 루프·GPU 실행은 포함하지 않았고, `models.py`·`train_permutation.py` 등 기존 파일은 수정하지 않았다.
CPU 테스트만 실행했다.

구현 파일:

- [korean_tokenization.py](../src/ecore_lite/korean_tokenization.py) — 토크나이저 3종, 어휘/오프셋 API, 실측 함수
- [korean_task.py](../src/ecore_lite/korean_task.py) — 과제 2종, 검증 파서, loss mask, collator
- [test_korean_pilot.py](../tests/test_korean_pilot.py) — CPU 단위 테스트
- 이 문서

핵심 수치(기본 시드 `20261226`):

| 항목 | 실측 |
|---|---:|
| train / OOD 예시 | 735 / 384 |
| 길이 정의 | 규칙(연산) 개수. train 1–8, OOD 9, 10, 12, 16 |
| vocab: syllable / jamo / bpe | 87 / 57 / 457 (BPE 요청 800, 실제 457) |
| OOD 평균 토큰: syllable / jamo / bpe | 329.6 / 639.9 / 201.6 |
| OOD 최대 토큰: syllable / jamo / bpe | 535 / 1,021 / 345 |
| 이론 우연 정확도 | 1/3 (세 답안, 길이별 정확히 균형) |
| 테스트 | `19 passed, 1 warning` |

---

## 1. API 사용 예

```python
from ecore_lite.korean_task import (
    OOV_STRESS_TEXTS,
    KoreanSupervisedCollator,
    build_pilot_dataset,
    encode_supervised,
    verify_completion,
)
from ecore_lite.korean_tokenization import (
    build_pilot_tokenizers,
    evaluate_tokenizer,
)

# 결정론적 train/OOD 데이터. 기본 seed=20261226, train 길이 1..8, OOD 9/10/12/16
ds = build_pilot_dataset()

# 토크나이저는 반드시 train split만으로 fitting한다.
tokenizers = build_pilot_tokenizers(ds.train_texts())   # keys: syllable, jamo, bpe
example = ds.train[0]

print(example.prompt)             # 자연어 한국어 프롬프트(끝에 개행 포함)
print(example.completion)         # '<생각>상태0→…→상태L</생각><답>답</답>'
assert verify_completion(example, example.completion).ok

bpe = tokenizers["bpe"]
encoding = encode_supervised(example, bpe, add_eos=True)
batch = KoreanSupervisedCollator(bpe)(ds.train[:4])

print(len(encoding.prompt_ids), encoding.completion_len, sum(encoding.loss_mask))
print(batch.input_ids.shape, batch.labels.shape, batch.loss_mask.shape)
# 인과언어모델 손실의 일반적인 정렬:
#   logits[:, :-1]이 labels[:, 1:]을 예측, supervised 위치는 loss_mask[:, 1:]

report = evaluate_tokenizer(
    bpe, ds.ood, stress_texts=OOV_STRESS_TEXTS, boundary_max_examples=32
)
print(report["overall"]["tokens_mean"])       # 201.578
print(report["boundaries"]["word"]["f1"])     # 0.767 (앞 32개 기준; 전체 OOD는 0.754)
print(report["stress"]["unk_rate"])           # 0.0 (byte-level)
```

- `encode_supervised`는 `prompt_ids`, `completion_ids`, `input_ids`, `labels`(-100은 비학습), `loss_mask`(완성 토큰만 True)를 가진 불변 dataclass `SupervisedEncoding`을 돌려준다.
- `completion_ids`에는 기본적으로 EOS(토큰 3)가 붙고 loss mask에도 포함된다(`add_eos=False`로 끌 수 있음).
- `KoreanSupervisedCollator`는 `input_ids [B,T]`, `labels [B,T]`, `loss_mask [B,T]`(bool), `attention_mask [B,T]`, `lengths`, `prompt_lengths`, `example_ids`를 가진 `SupervisedBatch`를 만든다. 오른쪽 패딩: id는 0, label은 -100, mask는 False, attention은 0.
- `collate_supervised(list_of_encodings)`와 한 번에 처리하는 `batch_encode_supervised(examples, tokenizer)`도 있다.
- `SupervisedEncoding`에는 `prompt_ids`/`completion_ids`가 따로 있어 encoder-decoder식 래퍼에도 그대로 쓸 수 있다. 프롬프트와 완성은 별도로 인코딩되며, 파일럿 토크나이저에서는 `encode(prompt + completion) == encode(prompt) + encode(completion)`가 성립한다(테스트로 확인).

### 토크나이저 공통 API

| API | 의미 |
|---|---|
| `encode(text) -> list[int]` | 특수 토큰을 자동으로 붙이지 않음 |
| `encode_with_offsets(text) -> TokenizedText` | `ids`, `pieces`, 원문 문자 오프셋 |
| `decode(ids, skip_special_tokens=True) -> str` | 가능한 범위의 역변환. UNK는 `\ufffd`로 노출 |
| `vocab_size`, `vocab` | 전체 어휘 수, `piece -> id` 사전 |
| `vocab_info() -> dict` | JSON 직렬화 가능한 어휘 요약 |
| `seen_ids` | 토크나이저 학습 말뭉치를 인코딩했을 때 실제로 나온 토큰 id 집합 |
| `pad_token_id`, `unk_token_id`, `bos_token_id`, `eos_token_id` | 공통으로 0, 1, 2, 3 |

특수 토큰은 세 전략 모두 `<pad>=0, <unk>=1, <bos>=2, <eos>=3`이다. `<bos>`는 자동으로 붙이지 않는다.

---

## 2. 토크나이저 전략 3종

| 키 | 클래스 | 토큰 단위 | 전체 / 내용 vocab | 기본 설정 |
|---|---|---|---:|---|
| `syllable` | `SyllableTokenizer` | 유니코드 문자 1개(보통 한글 음절 1개) = 1토큰 | 87 / 83 | train 말뭉치에서 문자 어휘 학습 |
| `jamo` | `JamoTokenizer` | NFD 자모 시퀀스 | 57 / 53 | 기본은 겹받침 11종을 두 자모로 추가 분해, NFC로 재합성 |
| `bpe` | `BPETokenizer` | `tokenizers` 라이브러리의 경량 ByteLevel BPE | 457 / 453 | `vocab_size` 요청 800, `min_frequency=2`, 공백 청크 분리 |

- **syllable**: `"빨강과"` → `["빨","강","과"]`. 공백·문장부호도 문자 토큰이다. train 말뭉치에 없는 문자는 `<unk>`가 된다. vocab 83개 문자 외의 일반 한국어는 즉시 OOV.
- **jamo**: `decompose_jamo`는 `unicodedata.normalize("NFD", text)`를 사용한다. 기본 `split_compound_finals=True`에서는 겹받침 11종(ㄳ, ㄵ, ㄶ, ㄺ, ㄻ, ㄼ, ㄽ, ㄾ, ㄿ, ㅀ, ㅄ)을 두 개의 trailing jamo로 더 쪼갠다. 예: `닭` → `ᄃ, ᅡ, ᆯ, ᆨ` (4토큰). `split_compound_finals=False`이면 순수 NFD로 `ᄃ, ᅡ, ᆰ` (3토큰)이다. 디코딩은 겹받침 재결합 뒤 NFC 합성. 호환 자모(예: U+3131 `ㄱ`)는 NFD가 건드리지 않으므로 단일 문자 토큰으로 남는다. 정규 왕복 정의역은 NFC 정규화된 텍스트다.
- **bpe**: `tokenizers` 0.23.3의 `Tokenizer(BPE(unk_token="<unk>"))`에 `ByteLevel`을 사용한다. 초기 알파벳은 256개 바이트 심볼(전체 260개 = 4 특수 + 256 바이트)이고, 그 위에 train 말뭉치에서 병합을 학습한다. GPT-2식 `ByteLevel` 분절 뒤 `Split(Regex("Ġ"), behavior="isolated")`로 공백 바이트를 별도 청크로 떼어 낸다. ByteLevel이므로 어떤 유니코드 텍스트도 UNK 없이 왕복 인코딩/디코딩된다. `byte_level=False`로 문자 단위 BPE 변형도 만들 수 있으며, 이 경우 train에 없는 문자는 `<unk>`가 된다. sentencepiece나 네트워크 설치는 사용하지 않는다.
- BPE에 요청한 800은 이 작은 train 말뭉치에서 병합 후보가 소진되어 실제 457개(특수 4 + 바이트 256 + 병합 197)가 됐다. `vocab_info()["requested_vocab_size"] == 800`, `vocab_size == 457`로 확인할 수 있다. 요청 값을 키우는 것만으로 어휘가 늘지 않는다.

### 조사·어미, 구분자, 숫자/기호, OOD·RLT 관점 장단점

| 관점 | syllable | jamo | byte-level BPE |
|---|---|---|---|
| 조사·어미/형태소 | 음절마다 경계가 생겨 조사·어미가 분리되지만, 형태소 인식이 아니라 모든 음절이 쪼개짐 | 모든 음절을 자모로 쪼개 조사·어미의 음절 경계가 더 잘게 흐려짐. 자모 시퀀스가 형태소 경계와 일치하지 않음 | 자주 나오는 어절·어절 일부를 병합해 토큰 수가 크다. 대신 형태소 경계를 **가로질러** 병합할 수 있다(실측 OOD 형태소 recall 0.815) |
| 공백/구분자 | 공백·문장부호가 각각 1토큰. 단어 경계는 보존(recall 1.0)되지만 단어 안 음절마다 토큰이 생겨 정밀도가 낮음 | 공백·문장부호가 각각 토큰이고, 한 음절 안에도 여러 토큰 경계가 생김 | GPT-2식 분절 + 공백 분리로 단어 경계 recall 1.0. 다만 토큰 하나가 여러 음절·형태소를 포함할 수 있음(형태소 recall 0.815) |
| 숫자/기호 | train에 있으면 1문자=1토큰, 없으면 문자마다 UNK. 숫자열은 자릿수만큼 토큰 | 숫자·기호도 NFD에서 그대로 1문자 토큰. 미등록이면 UNK | 바이트 수준이라 UNK는 없음. 그러나 train에서 보지 못한 바이트 토큰은 임베딩이 학습되지 않은 채 등장할 수 있음(스트레스 문자열에서 unseen token rate 89.6%) |
| OOD 길이 일반화 | 연산 수에 거의 선형. OOD 평균 329.6, 최대 535토큰 | 연산 수에 선형이지만 음절당 2–4토큰이라 OOD 평균 639.9, 최대 1,021토큰 | 같은 OOD에서 평균 201.6, 최대 345토큰. syllable 평균의 약 0.61배. train/OOD 모두 vocab OOV 없음 |
| RLT 상태 전달 | 토큰마다 RLT-lite의 순환 상태 업데이트가 일어남. 음절 하나가 상태 전달 1스텝 | 상태 업데이트 스텝이 가장 많아(OOD 평균이 syllable의 약 1.94배) 상태 경로가 길어지고 `max_pos`·계산·희석 위험 | 상태 업데이트 수가 가장 적어 고정 `max_pos` 예산에 유리. 반면 병합 토큰 내부의 미세한 규칙/형태소 구분은 사라짐 |
| 어휘 비용 | 87 (내용 83) | 57 (내용 53) | 457 (내용 453) — 그래도 완전한 현대 한글 음절 11,172개 어휘보다 훨씬 작음 |

토크나이저는 과제 의미를 바꾸지 않는다. 같은 `prompt`/`completion` 문자열에 대해 토큰 id만 달라지고 `answer`, `state_trace`, 검증 함수는 동일하다. 실측 함수 `evaluate_tokenizer`/`evaluate_tokenizers`가 같은 예시에서 토큰 수, 경계, UNK, 미관측 토큰, 왕복률을 계산한다.

### 경계 정렬 지표의 정의

- **character-projected 경계**: 토큰 접두부를 디코딩했을 때 원문의 완전한 접두부가 되는 위치만 문자 경계로 인정한다. 예를 들어 자모 토크나이저가 한 음절 안에서 만드는 경계나 ByteLevel BPE의 바이트 중간 절단은 문자 경계가 아니다. gold 경계는 `word_spans` 또는 `morpheme_spans`의 내부 시작·끝 위치 전부다.
- **all-token 경계**: `len(ids)-1`개의 모든 토큰 접합을 경계 후보로 세고, gold 경계에 떨어질 때만 정답으로 센다. 자모 토크나이저의 음절 내부 과분할을 드러내기 위한 보조 지표다. syllable/jamo의 character-projected 값이 같은 이유는 자모 경계가 모두 한 음절 문자 안에 있어 그 관점에서 보이지 않기 때문이다.
- **morpheme gold의 한계**: 형태소 경계는 `korean_task.py`가 템플릿을 만들 때 표시한 파일럿용 분절(조사·어미·구두점 등을 나눈 것)이다. 전문 형태소 분석기나 일반 한국어 형태소 gold가 아니다.

---

## 3. 합성 과제 2종

### 공통 프로토콜

- `length` = 프롬프트에 들어 있는 **연산(규칙) 개수**. 문자 수나 토큰 수가 아니다. train은 1..8, OOD는 9, 10, 12, 16.
- 생각에는 **시작 상태 + 매 연산 직후의 상태**를 `→`(U+2192)로 이어 모두 드러낸다. 길이 L이면 상태가 L+1개다.
- 완성 형식(공백 없음):
  ```
  <생각>상태0→상태1→…→상태L</생각><답>답</답>
  ```
- `prompt`는 마지막 질문 줄 뒤에 개행 `\n`을 포함하고, `text == prompt + completion`이다. 길이에 따라 새로 생기는 숫자(예: 9, 10)가 OOD에 등장하지 않도록 프롬프트에 단계 번호를 넣지 않았다. OOD가 어휘 OOV와 교란되지 않게 하기 위해서다. 숫자/기호 위험은 별도 stress 문자열로 잰다.
- 프롬프트에 형식 지시문을 넣지 않았다. `<생각>…</생각><답>…</답>` 형식은 학습 대상 완성에서 배운다.
- `parse_completion(text)`는 두 태그 봉투를 엄격히 파싱하고 `(상태 튜플, 답)`을 반환한다. `verify_completion(example, generated)`는 `format_ok`, `thought_ok`(상태 추적 전체 일치), `answer_ok`(최종 답 일치), `ok`와 파싱 결과·오류를 돌려준다. 생성 문자열에 다른 말머리/꼬리, 빠진 태그, 빈 상태/답이 있으면 실패한다.

### 과제 1: `color_rewrite` (색 상태 추적)

단일 색 상태가 `빨강/파랑/노랑` 중 하나다. 각 규칙은 현재 색에 따른 조건부 치환이며, 다섯 규칙 모두 3색의 순열(전단사)이다.

| 규칙(프롬프트의 `.` 제외) | 빨강일 때 | 파랑일 때 | 노랑일 때 |
|---|---|---|---|
| 다음 색으로 | 파랑 | 노랑 | 빨강 |
| 이전 색으로 | 노랑 | 빨강 | 파랑 |
| 빨강과 파랑을 맞바꿔 | 파랑 | 빨강 | 노랑 |
| 파랑과 노랑을 맞바꿔 | 빨강 | 노랑 | 파랑 |
| 빨강과 노랑을 맞바꿔 | 노랑 | 파랑 | 빨강 |

실제 train 예시(`train/color_rewrite/L02/000`, 길이 2):

```text
시작 색은 노랑이야.
아래 규칙을 위에서부터 차례대로 적용해.
빨강과 노랑을 맞바꿔.
이전 색으로.
마지막 색은 뭐야?
```
```text
<생각>노랑→빨강→노랑</생각><답>노랑</답>
```

### 과제 2: `box_move` (세 자리 물건 이동)

- 자리(왼쪽→가운데→오른쪽 순서): `왼쪽, 가운데, 오른쪽`. 물건: `사과, 공, 열쇠`. 상태는 세 자리의 물건 순서를 쉼표로 이은 문자열(예: `공,사과,열쇠`)이다.
- 규칙 5종: `모두 왼쪽으로 한 칸 밀어`(왼쪽으로 한 칸, 왼쪽 끝은 오른쪽 끝으로 감싸기), `모두 오른쪽으로 한 칸 밀어`(반대 방향), 그리고 `사과와 공`, `공과 열쇠`, `사과와 열쇠`의 자리를 맞바꾸는 3종. 모두 6개 상태의 순열이다.
- 질문 위치 `query`는 왼쪽/가운데/오른쪽 중 무작위이며 답은 그 위치의 물건이다.

실제 train 예시(`train/box_move/L02/000`, 길이 2):

```text
왼쪽, 가운데, 오른쪽 세 자리에 사과, 공, 열쇠가 하나씩 있어.
처음에는 왼쪽에 공, 가운데에 사과, 오른쪽에 열쇠가 있어.
아래 규칙을 위에서부터 차례대로 적용해.
모두 오른쪽으로 한 칸 밀어.
모두 오른쪽으로 한 칸 밀어.
마지막으로 가운데에 있는 물건은 뭐야?
```
```text
<생각>공,사과,열쇠→열쇠,공,사과→사과,열쇠,공</생각><답>열쇠</답>
```

### 우연 정확도와 지름길 방지

- 답안 공간은 두 과제 모두 3개다. 각 규칙이 상태공간의 전단사이므로 시작 상태를 균등하게 고르면 최종 답도 균등하다. 추가로 OOD 생성기는 `(과제, 길이)`마다 답 세 개를 **정확히 16개씩** 넣도록 시작 상태를 역선택한다. 따라서 정답 라벨만 보고 찍는/길이만 보고 찍는 기준선의 이론 정확도와 실측 정확도는 정확히 1/3이다.
- OOD 기본 데이터에서 측정한 순진한 기준선(정확도):

| 과제 | 우연 | 시작 상태만 복사 | 마지막 규칙만 적용 |
|---|---:|---:|---:|
| color_rewrite | 0.333 | 0.333 | 0.391 |
| box_move | 0.333 | 0.391 | 0.245 |

- 길이 `L mod k`(k=2,3,4)별 train 최다답을 예측하는 카운팅 지름길은 모든 경우 정확히 1/3이다. 길이 16 OOD에서 길이 1·2 주기의 연산열은 0개다. 다섯 연산은 i.i.d. 균등 샘플링이며, 연산들이 비가환 순열을 이루므로 횟수만으로는 최종 상태가 정해지지 않는다.
- `chance_accuracy(benchmark)`는 1/3을 반환하고, `answer_distribution(examples)`로 라벨 균형을 확인할 수 있다. 위 수치는 얕은 지름길이 OOD를 "푼다"는 증거가 아니다(최대 0.391). 모델 학습에 의한 OOD 해결 가능성은 이 프로토타입이 검증하지 않는다.

---

## 4. train/OOD 통계와 실측 토큰 수

### 데이터 구성

`build_pilot_dataset()` 기본값: `seed=20261226`, `train_per_length=48`, `eval_per_answer=16`.
train과 OOD는 서로 다른 파생 시드로 생성되고, 텍스트·id 집합 모두 서로소이며 각 split 내부 중복도 없다(테스트 확인).

| split | 과제 | 길이 | 예시 수 |
|---|---|---|---:|
| train | color_rewrite | 1..8 | 351 (길이 1만 15개, 2..8은 각 48) |
| train | box_move | 1..8 | 384 (각 48) |
| ood | color_rewrite | 9, 10, 12, 16 | 192 (각 48) |
| ood | box_move | 9, 10, 12, 16 | 192 (각 48) |
| 합계 | | | 1,119 |

길이 1의 `color_rewrite`는 가능한 고유 프롬프트가 15개뿐이라 의도적으로 15개만 둔다. OOD 각 (과제, 길이) 48개는 답 세 개가 각각 16개씩이다. train은 자연 샘플링(시작 상태 균등, 연산 i.i.d. 균등)이라 답이 균형 잡혀 있지 않다.

### 어휘 실측 (train split으로만 fitting)

| 키 | vocab 전체 | 내용 토큰 | seen_ids 수 | 비고 |
|---|---:|---:|---:|---|
| syllable | 87 | 83 | 83 | train에 나온 문자(한글 음절·공백·구두점) |
| jamo | 57 | 53 | 53 | 자모 토큰 44 + 기타 9 |
| bpe | 457 | 453 | 66 | 요청 800, 실제 457. 특수 4 + 바이트 256 + 병합 197 |

`seen_ids`는 어휘 크기가 아니라 **학습 말뭉치를 실제 인코딩했을 때 방출된 id** 수다. BPE의 경우 학습된 중간 병합 토큰 대부분은 최종 토큰열에서 더 긴 토큰에 흡수되어 등장하지 않는다.

### 토큰 수 (텍스트 = 프롬프트 + 완성, EOS 제외)

| 전략 | split | n | 평균 | 중앙값 | 최소–최대 | p95 | 총합 |
|---|---|---:|---:|---:|---:|---:|---:|
| syllable | train | 735 | 195.1 | 174.0 | 77–341 | 336 | 143,396 |
| syllable | ood | 384 | 329.6 | 332.5 | 180–535 | 533 | 126,575 |
| jamo | train | 735 | 377.8 | 352.0 | 148–650 | 641 | 277,703 |
| jamo | ood | 384 | 639.9 | 655.0 | 354–1,021 | 1,016 | 245,724 |
| bpe | train | 735 | 117.6 | 102.0 | 45–215 | 207 | 86,435 |
| bpe | ood | 384 | 201.6 | 197.0 | 107–345 | 335 | 77,406 |

OOD 과제별 평균(최대):

| 전략 | color_rewrite | box_move |
|---|---|---:|
| syllable | 231.1 (307) | 428.2 (535) |
| jamo | 462.5 (627) | 817.3 (1,021) |
| bpe | 134.6 (176) | 268.6 (345) |

OOD 길이별 평균 토큰:

| 길이(연산 수) | syllable | jamo | bpe |
|---:|---:|---:|---:|
| 9 | 277.1 | 537.8 | 168.5 |
| 10 | 295.9 | 574.5 | 180.8 |
| 12 | 334.6 | 650.0 | 204.9 |
| 16 | 410.9 | 797.3 | 252.1 |

최대는 길이 16에서 syllable 535, jamo 1,021, bpe 345다. `max_pos` 산정에는 EOS 1개를 더해야 한다.

### 경계 정렬 실측

gold는 템플릿 수준 word/morpheme 스팬, 지표는 앞의 정의를 따른다. P/R/F1은 character-projected, "전체-토큰 F1"은 단어/형태소 각각의 all-token F1이다.

| 전략 | split | 단어 P / R / F1 | 형태소 P / R / F1 | 전체-토큰 F1 (단어 / 형태소) |
|---|---|---:|---:|---:|
| syllable | train | 0.373 / 1.000 / 0.544 | 0.649 / 1.000 / 0.787 | 0.544 / 0.787 |
| syllable | ood | 0.369 / 1.000 / 0.539 | 0.662 / 1.000 / 0.797 | 0.539 / 0.797 |
| jamo | train | 0.373 / 1.000 / 0.544 | 0.649 / 1.000 / 0.787 | 0.323 / 0.501 |
| jamo | ood | 0.369 / 1.000 / 0.539 | 0.662 / 1.000 / 0.797 | 0.319 / 0.508 |
| bpe | train | 0.622 / 1.000 / 0.767 | 0.861 / 0.797 / 0.828 | 0.767 / 0.828 |
| bpe | ood | 0.605 / 1.000 / 0.754 | 0.884 / 0.815 / 0.848 | 0.754 / 0.848 |

- 세 전략 모두 word recall 1.0: 어떤 토큰 경계도 단어 중간을 가로지르지 않는다(문자 투영 기준).
- syllable/jamo는 word precision이 낮다. 단어 안의 모든 음절 경계가 토큰 경계라 gold가 아닌 경계가 많기 때문이다.
- BPE는 공백 분리 덕에 word precision/F1이 가장 높지만, 형태소 경계를 병합해 형태소 recall은 0.815(OOD)로 떨어진다. syllable/jamo의 형태소 recall은 1.0이다.
- 자모의 과분할은 character-projected 지표에는 보이지 않으므로 all-token F1(단어 0.319, 형태소 0.508)로 따로 보고한다.

### OOV 스트레스 실측

어휘 위험 측정용으로만 쓰는 4개 문자열(`OOV_STRESS_TEXTS`):

```text
뷁쀍훟 햇볕
0123456789 #$%&@
Latin words and emoji 🌞
새로운 고유어: 뫄봐
```

이들은 train/OOD 예시나 토크나이저 fitting에 들어가지 않았다.

| 전략 | 토큰 수 | UNK 토큰 | unk_rate | unseen_token_rate | roundtrip_rate |
|---|---:|---:|---:|---:|---:|
| syllable | 56 | 45 | 0.804 | 0.804 | 0.000 |
| jamo | 77 | 40 | 0.519 | 0.519 | 0.000 |
| bpe | 77 | 0 | 0.000 | 0.896 | 1.000 |

- syllable/jamo는 미등록 문자를 UNK로 잃고, 디폴트 디코딩에서 `\ufffd`로 드러난다.
- byte-level BPE는 UNK 없이 어떤 텍스트도 정확히 왕복하지만, 스트레스 문자열에서 방출된 토큰의 89.6%는 train 인코딩에서 한 번도 나오지 않은 id다. 즉 "UNK 0"이 "임베딩이 학습된 토큰"을 뜻하지 않는다.
- 반대로 닫힌 어휘인 기본 OOD에서는 세 전략 모두 `unk_rate=0`, `unseen_token_rate=0`, `roundtrip_rate=1.0`이다(테스트 및 실측).

---

## 5. 테스트

실행 명령과 결과:

```powershell
.\.venv-rocm\Scripts\python.exe -m pytest -q tests\test_korean_pilot.py
# 19 passed, 1 warning (실행마다 시간은 조금 달라짐: 관측 4.8–5.6s)
```

경고 1건은 `anyio` pytest 플러그인의 `CallSpec2` 개명 deprecation 경고로 이 과제 코드와 무관하다. 테스트는 CPU만 사용한다.

검증 범위:

- 토크나이저 공통 API, vocab 크기/내용, 특수 토큰 id, `vocab_info()` JSON 직렬화, `id_to_piece` 왕복
- train/OOD 샘플의 encode/decode 왕복 및 오프셋 shape (세 전략)
- 음절 토크나이저 UNK·정확한 문자 오프셋, 자모 겹받침 11종의 분해/재합성, raw NFD 모드, `닭` 4토큰
- byte-level BPE의 임의 텍스트(UNK 없는) 왕복과 문자 단위 BPE 변형의 UNK
- 기본 데이터 스냅샷(735/384, 길이별 개수), 어휘 스냅샷(87/57/457), train/OOD 길이 집합
- 다섯 규칙이 모두 순열인지, 1,119개 전 예시를 다시 계산한 상태 추적과 gold 답 일치
- gold 완성 검증, 잘못된 답/중간 상태/빠진 상태/태그 누락/군더더기 거부
- train/OOD 텍스트·id 누출 0, split 내부 중복 0, OOD 길이별 정답 16개씩 균형, 카운팅 기준선 정확히 1/3, 시작 상태 복사·마지막 규칙만 적용 기준선 < 0.45, 길이 16 주기열 0
- 닫힌 OOD에서 UNK/unseen 0·왕복 1.0, stress 문자열의 OOV 위험
- 토큰 수/경계 지표, `evaluate_tokenizer(s)`의 그룹별 키와 JSON 직렬화
- `SupervisedEncoding`의 prompt/완성 id·label·mask 정합성, EOS 포함/제외, `encode(prompt+completion)` 가산성
- collator의 batch shape, dtype, right padding(id 0 / -100 / False / 0), attention, lengths, mask 합, `collate_supervised`·`batch_encode_supervised` 일치, 빈 배치 거부

---

## 6. 추천 조합과 통합 이슈

### 추천

1. **Phase 2 주 실험: `bpe` (ByteLevel BPE, 실제 vocab 457)**. 같은 OOD에서 syllable 대비 평균 토큰 0.61배, 최대 345토큰으로 RLT-lite의 토큰별 순환 업데이트 수와 `max_pos` 부담이 가장 작다. `encode_supervised` + `KoreanSupervisedCollator(add_eos=True)`를 그대로 쓸 수 있고, 닫힌 OOD에서 UNK 0·왕복 1.0이다. 단, OOD 임베딩 미관측 위험은 stress 실측으로 별도 보고한다.
2. **핵심 기준선/해석용: `syllable` (vocab 87)**. 같은 과제 의미·같은 데이터에서 토큰화만 바꾼 비교군. 토큰 수가 약 1.63배라 더 어렵지만 가장 투명한 기준선이다.
3. **`jamo`는 기본 모델용이 아니라 토크나이저 ablation/분석용**으로 둔다. OOD 평균 640, 최대 1,021토큰이라 `RLTLite`의 기본 `max_pos=64`로는 크게 부족하고 상태 전달 스텝이 과도하게 길어진다. 겹받침 처리/경계 분석 질문에만 제한적으로 사용한다.

`max_pos` 최소 안전값(기본 OOD 최대 토큰 + EOS 1, 여유 포함):

| 전략 | 관측 최대(EOS 포함) | 권장 `max_pos` |
|---|---:|---:|
| bpe | 346 | **512 이상** |
| syllable | 536 | 640 이상 |
| jamo | 1,022 | 1,152 이상 |

기본 `RLTLite`/`build_model`의 `max_pos=64`는 train 최대 토큰(BPE 215)조차 담지 못한다. 래퍼에서 반드시 키워야 한다.

### 남은 통합 이슈 (기존 `models.py`는 수정하지 않음)

1. **단일 query 로짓 → per-position 로짓 래퍼 필요.** `RLTLite.forward(tokens, query_pos)`는 `query_pos`가 배치당 하나라 각 행에서 마지막 query 위치 하나의 로짓만 반환한다. 인과 LM 학습은 완성 토큰 위치마다 로짓이 필요하다. 래퍼에서 (a) 모든 감독 위치를 순회하는 query_pos 배치로 여러 번 호출하거나, (b) 인코더/상태를 시퀀스 전체 위치에 대해 읽어 내는 방식으로 확장해야 한다. 이 프로토타입은 데이터와 `labels`/`loss_mask`만 제공한다.
2. **`head`와 출력 버퍼의 5-클래스 하드코딩.** [models.py](../src/ecore_lite/models.py)의 `RLTLite`는 `self.head = nn.Linear(d_model, 5)`이고 `forward`에서 `out = state.new_zeros((b, 5))`를 만든다. 이 파일럿 vocab은 87/57/457이므로 래퍼가 vocab 크기의 출력층(또는 vocab logits로 사상)으로 바꿔야 한다.
3. **PAD id 불일치.** `RLTLite`의 `nn.Embedding(..., padding_idx=vocab_size - 1)`는 마지막 id를 패딩으로 가정하지만, 이 파일럿 토크나이저의 PAD는 0이다. 래퍼에서 `padding_idx`/임베딩을 맞추거나 패딩 위치를 attention으로 확실히 가려야 한다. 패딩 label은 -100이다.
4. **`max_pos`.** 기본 64는 부족하다. 위 표 참조. 위치 임베딩을 절단하지 말고 충분히 잡거나 위치 처리 방식을 바꿔야 한다.
5. **손실 정렬.** `labels`와 `loss_mask`는 `input_ids`와 같은 위치 정렬이다. 인과 LM에서는 `logits[:, :-1]`과 `labels[:, 1:]`, `loss_mask[:, 1:]`를 짝지어 `ignore_index=-100` 교차엔트로피를 계산하면 된다. 첫 완성 토큰은 프롬프트의 마지막 토큰 위치 로짓이 예측한다. `completion_ids`에는 기본 EOS가 포함되고 mask=True다.
6. **생성·정지 조건.** 파일럿은 BOS를 자동으로 넣지 않는다. 생성은 프롬프트 토큰 뒤에서 시작해야 하며 EOS(3)에서 멈춘다. 검증은 `verify_completion`으로 하고, question 끝의 개행도 프롬프트의 일부임을 잊지 않는다.
7. **OOV/UNK 처리.** syllable/jamo는 OOV에서 UNK를 내고 디코딩 시 `\ufffd`가 된다. BPE도 OOD에서 UNK 0일 뿐 미관측 바이트 임베딩 문제가 남는다. OOD 평가는 `evaluate_tokenizer`의 `unk_rate`/`unseen_token_rate`/`roundtrip_rate`를 함께 보고한다.
8. **RLT 비용/일반화 해석.** RLT-lite는 토큰마다 순환 업데이트를 하므로 토큰화가 학습 난이도와 상태 경로 길이를 바꾼다. 길이 일반화 성공 여부는 실제 모델 학습으로만 판단할 수 있으며 이 프로토타입은 그 결론을 내리지 않는다.

---

## 7. 한계

- 이 과제는 작은 닫힌 어휘의 **합성** 벤치마크다. 자연어 이해·상식·실제 형태소 분석 성능의 대리 지표가 아니다. 한국어 지시는 템플릿 문장이고 어휘가 작다.
- "형태소 경계" gold는 템플릿 작성 시 표시한 파일럿용 분절이며 전문 형태소 분석기 정답이 아니다. 경계 P/R은 이 인공 gold에 대한 상대 비교일 뿐이다.
- 토크나이저 통계는 기본 시드/기본 데이터(735 train)에 대한 1회 실측이다. 데이터 크기·시드·BPE 설정을 바꾸면 실제 vocab과 토큰 수, 경계 값이 달라진다. BPE 요청 vocab 800이 실제 457이 된 것도 이 코퍼스 크기의 결과다.
- syllable/jamo는 train 말뭉치 문자 어휘만 배우므로 일반 한국어에서 OOV가 크다. 전체 현대 한글 음절 11,172개 어휘나 공개 한국어 토크나이저와 비교하지 않았다. jamo의 정규 왕복 정의역은 NFC 텍스트이고 호환 자모는 단일 토큰으로 남는다.
- ByteLevel BPE는 어떤 문자열도 UNK 없이 왕복하지만, OOV 바이트 토큰은 임베딩이 학습되지 않았을 수 있다(stress unseen 89.6%). "UNK 0"을 OOV 안전성으로 해석하면 안 된다.
- OOD는 연산 수가 9, 10, 12, 16인 경우만 다루며, 11과 13–15 등은 없다. 한 길이당 OOD 예시가 과제별 48개(답 16개씩)로 작아 우연 수치 외의 미세한 차이는 통계적으로 해석하기 어렵다.
- 우연 정확도와 기준선은 **데이터 설계의 성질**이다. 소형 모델이 train을 학습할 수 있는지, OOD에서 실제로 일반화하는지는 아직 검증하지 않았다.
- 완성 형식 지시가 프롬프트에 없다. 모델은 학습 완성으로 형식을 배워야 하며, 파서는 `<생각>...</생각><답>...</답>` 봉투에 엄격하다. 박스 상태의 쉼표 주변 공백 등 다른 표기도 gold와 다르면 실패한다.
- 프롬프트에 단계 숫자를 의도적으로 뺐으므로 이 데이터만으로 숫자/기호 처리 일반화를 평가하지 않는다. 숫자/기호는 OOV stress로만 측정했다.
- collator는 단순 right padding만 한다. packing/truncation/sliding window, gradient checkpoint 등은 없고 CPU 텐서만 반환한다. 생성 함수는 제공하지 않는다.
- 모든 테스트는 CPU에서 돌았고 GPU 커널/혼합정밀도/실제 학습 루프는 실행하지 않았다.
