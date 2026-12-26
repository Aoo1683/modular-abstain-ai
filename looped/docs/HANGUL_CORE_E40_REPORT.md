# HANGUL-CORE E40: 통합 한국어 CLI 진입점 + gate split 재분석

작성일: 2026-12-26 (KST), 새 목표 Round 38

## 0. 한 줄 결과

### 1. 실행 가능한 한국어 대화 CLI

`python -m hangul_core.chat_cli`로 통합 대화를 실제 실행할 수 있게 했다.

- 대화형 REPL: `나:` 입력 → `모델:` 응답
- `--demo`: 대표 흐름을 한 번에 출력
- `도와줘`, `종료`/`quit`/`exit` 지원
- 내부적으로 E35 `UnifiedDialogueManager`를 사용 → 기존 5과제·퀴즈·E19
  유도대화·n5/n6 순열귀납·부분증거 대화를 한 세션에서 사용
- 실제 `--demo` 실행으로 다음 흐름 확인:
  1. 통합 도움말
  2. 색 규칙 퀴즈 생성 → “모르겠어” → 정답·생각·검증 공개
  3. 부분증거 n=5 순열 prompt → 후보 답 `파랑 / 초록` + probe 질문
  4. `초록→초록` → `<생각>…</생각><답>파랑</답>`
  5. 통합 초기화

### 2. E37 gate의 discovery split 제외 재분석

E39의 3 split 중 E37 gate를 발견한 split `20261226`을 제외하고, 새 두 split
`20261227`·`20261228`만 평균:

| threshold | mean coverage | mean accuracy on accepted |
|---:|---:|---:|
| 1 (majority all) | 100% | 85.25% |
| **2/3 동의** | **87.41%** | **92.09%** |
| 3/3 동의 | 42.52% | 98.24% |

→ E37의 2/3 gate 이득이 gate를 발견한 데 쓰이지 않은 split에서도 재현된다.
(단 E39는 1,500-step 학습, E37은2,500-step.)

## 1. CLI — `src/hangul_core/chat_cli.py`

```powershell
cd C:\looped
.venv-rocm\Scripts\python.exe -m hangul_core.chat_cli
# 또는 대표 흐름 한 번에:
.venv-rocm\Scripts\python.exe -m hangul_core.chat_cli --demo
```

- `run_cli(manager=None, in_stream=None, out_stream=None)`:
  - 실제 터미널이면 `input("나: ")`; 테스트/데모면 iterable 입력.
  - 종료어는 `종료`, `quit`, `exit`.
- `main(argv)`: `--demo`만 지원하는 최소 argparse-less 진입점.
- `DEMO_MESSAGES`: 도움말→퀴즈→정답공개→부분증거→probe응답→초기화→종료.

### 실행 예시(요약)

```text
> 색 규칙 문제 내줘
모델: [색 규칙 퀴즈] ...
> 모르겠어
모델: 정답은 '빨강'입니다.
      생각: 파랑→노랑→…→빨강
      검증: 통과.
> 상태 수: 5
  규칙을 예시로 알려줄게.
  예시: 빨강→노랑, 파랑→보라, 노랑→빨강
  질문: 보라 다음은?
모델: 예시만으로는 질문의 답을 하나로 정할 수 없습니다.
      가능한 답은 파랑 / 초록입니다. …
> 초록→초록
모델: <생각>…</생각><답>파랑</답>
```

## 2. 검증

- `--demo` 직접 실행 성공. 통합 도움말·퀴즈 공개·부분증거·probe응답·초기화가
  실제 한 세션에서 이어졌다.
- CLI exit 처리 단위 테스트 추가 → 전체 **112 passed**.
- E39 held-out split 재분석 artifact:
  `results/hangul_core/e39_multisplit_agreement_gate/heldout_e37_split.json`

## 3. 한계

- CLI는 단순 REPL이며 웹 UI·음성·세션 저장·로그 영속화·멀티유저 없음.
- 대화 관리는 E35 통합 라우터의 결정론적 규칙 기반. 학습된 라우터 아님.
- 한국어 자유 문장은 E38에서 설계한 변형 템플릿 범위만 지원.
- CLI는 각 관리자의 seed0 체크포인트만 로드. E37/E39 seed 합의 게이트는
  오프라인 분석이며 CLI 응답 runtime에는 아직 연결하지 않았다.
- `--demo`는 고정 시나리오이며 정답을 하드코딩해 검증한 것이 아니다.
- E39 discovery split 제외 재분석은 같은 E39 9-run 데이터의 사후 재집계이며
  새로운 독립 학습은 아니다. E39 각 split은1,500 steps.
- 전체 시스템은 여전히 작은 합성 과제(상태 3–10, 4–26 상태)의 연구 prototype.

## 4. 다음 라운드

1. CLI에 seed 합의/불확실성 abstention/확신도 표시 연결.
2. E39 gate threshold를 validation으로 선택하는 사전 절차 실험.
3. affine 전체·D₇의 안정성 개선 연구.
4. README 사용법에 CLI 예시 반영.

## 5. 산출물

| 내용 | 경로 |
|---|---|
| 한국어 대화 CLI | `src/hangul_core/chat_cli.py` |
| CLI 테스트 | `tests/test_hangul_core_chat_cli.py` (전체 112 passed) |
| E39 discovery split 제외 재분석 | `results/hangul_core/e39_multisplit_agreement_gate/heldout_e37_split.json` |
| 통합 라우터 | `src/hangul_core/unified_dialogue.py` |

