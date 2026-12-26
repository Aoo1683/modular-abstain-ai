# 최고 후보 정리 + Hermes Agent Tool-use 테스트 (2026-12-26)

> **후속 업데이트:** 아래 “실패”는 초기 base top24 테스트 기록이다. 이후 다양한 방법론으로 **해결**(LoRA40 + synthetic tool-call SFT + post-tool context compaction)했다. 최종 결과는 [HERMES_TOP24_TOOL_USE_SOLUTION.md](HERMES_TOP24_TOOL_USE_SOLUTION.md) 참조.

## 1. 정리

**활성 모델은 `models/ecore4b_qwen4core_top24` (Qwen4-35B top-24 usage-selected core, 5.805B) 하나만 남겼다.**

- 이동한 모델 (C:\looped\models → archive):
  - `ecore4b_qwen4core_top24_reamalign` (10.83GB)
  - `ecore4b_qwen4core_top24_reamavg` (10.83GB)
  - `Qwen3.5-4B` (8.7GB, Qwen3.5-4B reference/base of E-CoRe-4B)
- 이동한 adapter/checkpoint (results\qwen4_core → archive): expert-LoRA, LoRA40, LoRA120, task-mixture LoRA, RL LoRA, probe LoRA, router_ft20/60 state — 총 8 files.
- archive: `D:\cale_weights\looped_archive_20261226\` (+ `manifest.json`, `README.md`). 총 **32.98GB**를 C:에서 이동.
- C: free 19.6→**113.98GB**. 모델 파일은 삭제하지 않았다. 실험 JSON/로그/보고서는 증거로 C:\looped에 남겼다.
- 오래된 8090 Cale 3B 서버와 C:\Local_3B_Agent 자산은 이번 35B 후보 정리 범위 밖이라 건드리지 않았다.

## 2. Hermes Agent 연결

### server

- `C:\looped\servers\qwen4_top24_server.py` — OpenAI-compatible `/v1/chat/completions` + SSE + `/v1/models` + `/health`.
- **127.0.0.1:8091**, model id `qwen4core-top24`, GPU BF16. `health` OK: `{"status":"ok","model":"qwen4core-top24"}`.
- Qwen4 native tokenizer/template 사용: `apply_chat_template(messages, tools=..., tokenize=True, add_generation_prompt=True, enable_thinking=False, reasoning_effort="off")`, 응답은 `encoding_qwen4.parse_assistant_response_ids`로 파싱.
- server stdout: `servers/qwen4_top24_server.stdout.log`; 자체 log: `servers/qwen4_top24_server.log`; 마지막 요청: `servers/qwen4_top24_last_request.json`.

### Hermes config

- config: `C:\Users\hong0\AppData\Local\hermes\config.yaml`
- `providers.qwen4core` 추가:
  - api `http://127.0.0.1:8091/v1`, default_model `qwen4core-top24`, chat_completions, context_length 131072, supports_tools true.
- `model.default`을 `qwen4core-top24`, `model.provider=custom:qwen4core`, base_url 8091로 전환.
- 백업:
  - `servers/hermes_config_backup_pre_qwen4core.yaml` — provider 추가 전, 원래 default Cale 3B.
  - `servers/hermes_config_with_provider_pre_default.yaml` — provider 추가 후 default 전환 전.
- 초기 테스트 중에는 `tools.tool_search.enabled`를 auto→off→auto로 임시 변경 후 원복했다. 후속 해결에서는 실제 web_search schema를 노출하기 위해 **최종적으로 off**로 두었다(해결 보고서 참조).
- CLI 테스트만 수행했다. GUI가 새 provider/default를 즉시 표시하는지는 확인하지 않았다(새 세션/재시작 필요 가능).

### Hermes ↔ server 전송 검증

`hermes chat -q ... --oneshot -Q --provider custom:qwen4core -m qwen4core-top24 ...` 로 여러 번 실행했고, Hermes `agent.log`와 server log 모두에서 실제 요청을 확인했다:

- Hermes 로그: `provider=custom base_url=http://127.0.0.1:8091/v1 model=qwen4core-top24`
- server 로그: `CHAT messages=2 ...` 요청 수신.

## 3. Tool-use 테스트 결과 — 실패

모든 시도에서 응답의 `tool_calls`는 **0건**이었다. 즉 Hermes는 tool을 한 번도 실제로 실행하지 못했다.

| 시도 | tool schema | prompt tok | new tok | 초 | tool_calls |
|---|---|---:|---:|---:|---:|
| direct calc (직접 요청) | calc 1 | 207 | 160 | 67.5 | 0 |
| Hermes `-t clarify` | **0 (schema 없음)** | 1012 | 320 | 122.6 | 0 |
| Hermes `-t todo` (tool_search auto) | tool_search/tool_describe/tool_call 3 | 3522 | 70 | 41.6 | 0 |
| Hermes `-t web` (tool_search off) | web_extract/web_search 2 | 3469 | 320 | 140.9 | 0 |
| 위 web prompt, T=0.7 샘플 1 | web 2 | 3469 | 320 | 150.8 | 0 |
| 위 web prompt, T=0.7 샘플 2 | web 2 | 3469 | 240 | 112.8 | 0 |
| 위 web prompt, T=0.7 샘플 3 | web 2 | 3469 | 320 | 146.6 | 0 |
| 위 web prompt, T=0.7 샘플 4 | web 2 | 3469 | 45 | 28.7 | 0 |
| Qwen4 공식 lookup+calc, user only | lookup/calc 2 | 252 | 160 | 72.7 | 0 |
| Qwen4 공식 lookup+calc, simple system | lookup/calc 2 | 270 | 160 | 72.6 | 0 |

- greedy(T=0)와 T=0.7×4 샘플 모두 tool call이 없었다.
- 모델은 때로 `I will run the web_search...`, `I need to call web_search...` 같은 산문을 냈지만 **native `<tool_call>` 블록을 생성하지 않았고**, 출력은 문장 반복으로 끝났다.
- `-t clarify`는 tool schema가 아예 전송되지 않았으므로 tool-use 테스트로 치지 않는다.
- 공식 Qwen4 `TOOL_SYSTEM_PROMPT`는 이번 venv에서 의존성(`honest_eval`) 누락으로 그대로 import하지 못해, 공식 `NATIVE_TOOLS_SCHEMA`(lookup/calc)+간단한 시스템으로 대체했다. 그 경우에도 tool call은 없었다.

### 해석

- Hermes↔local server의 transport, provider 등록, chat template·tool schema 전달, 응답 반환은 정상 동작했다.
- **top-24 core는 tool-use 능력을 생성 단계에서 발현하지 못한다.** 이전 GSM8K CE/LoRA 실험에서 반복된 "확률은 회복되지만 생성·작업 수행은 회복되지 않는다" 패턴과 일치한다.
- 서버가 plain text를 tool_call로 강제 변환 하는 gate는 이번에 넣지 않았다. 그건 모델의 tool-use가 아니라 orchestration이므로 별도 선택 사항이다.
- Tool use를 실제로 하려면 top24에 tool-use adapter/finetuning을 추가하거나, round-trip native prompt를 더 단순화하고, 더 나은 reasoning-core 후보가 필요하다.

## 4. 산출·재현

- server: `C:\looped\servers\qwen4_top24_server.py` (현재 8091에서 실행 중)
- Hermes test 로그:
  - `servers/hermes_qwen4_clarify_test2.log` (clarify: 전송 성공, tools0)
  - `servers/hermes_qwen4_todo_test.log` (todo: tools3, no tool_calls)
  - `servers/hermes_qwen4_web_test.log` (web: tools2, no tool_calls)
- 직접 요청 tool-call 테스트 기록: `servers/qwen4_top24_server.log`, `servers/qwen4_tool_sampling_attempt.json`
- archive manifest: `D:\cale_weights\looped_archive_20261226\manifest.json`

## 5. 되돌리기

- Hermes provider/default 원복:
  - provider/default 전환 전으로: `Copy-Item C:\looped\servers\hermes_config_with_provider_pre_default.yaml C:\Users\hong0\AppData\Local\hermes\config.yaml`
  - provider 추가 전 원본: `Copy-Item C:\looped\servers\hermes_config_backup_pre_qwen4core.yaml C:\Users\hong0\AppData\Local\hermes\config.yaml`
- server 중지: 8091 `qwen4_top24_server.py` 프로세스(관리 background job) 종료.
- archive 복원: `D:\cale_weights\looped_archive_20261226\manifest.json`의 source/archive 경로대로 이동.
