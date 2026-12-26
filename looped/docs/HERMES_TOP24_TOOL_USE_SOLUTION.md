# Hermes top24 Tool-use 해결 보고 (2026-12-26 후속)

> **후속 업데이트:** 다른 도구 검증([HERMES_OTHER_TOOLS_VALIDATION.md](HERMES_OTHER_TOOLS_VALIDATION.md))에서 multi-tool SFT v2를 학습·적용했다. 현재 서버 adapter는 `results/qwen4_core/top24_multitool_lora_v2_adapters.pt`이고, web_search·web_extract·terminal 통과, file 도구는 tool 실행까지 통과·최종답은 부분, todo_list는 args 실패다. 아래 v1 성공 증거는 그대로 유효하다.

이전 보고([HERMES_TOP24_TOOL_USE_REPORT.md](HERMES_TOP24_TOOL_USE_REPORT.md))의 결론은 “Hermes 연결은 되지만 top24 core가 tool call을 전혀 못 낸다”였다. 후속 실험으로 **Hermes가 실제 web_search를 호출하고 그 결과로 정답을 내는 것까지 해결했다.** 단, 해결책은 base top24 단독이 아니라 **LoRA40 + synthetic tool-call SFT + post-tool context compaction**의 조합이다.

## 최종 성공 증거

| 질의 | 모델 행동 | Hermes tool 실행 | 최종 답 |
|---|---|---|---|
| “Use the web_search tool to find who won the 2024 Nobel Prize in Literature. Then report the answer.” | messages=2에서 native `tool_calls=[web_search(query="who won the 2024 Nobel Prize in Literature")]` | web_search 완료 (4858 chars) | “The 2024 Nobel Prize in Literature was awarded to the South Korean author Han Kang.” |
| held-out “Use the web_search tool to find the capital of Australia. Then report the answer.” (**provider 플래그 없이 Hermes 기본 설정**) | `web_search(query="capital of Australia")` | 완료 (4718 chars) | “The capital of Australia is Canberra.” |
| 자연어만 “Who won the 2024 Nobel Prize in Literature? Answer briefly.” | `search_files(query="2024 Nobel Prize in Literature")` — **없는 tool name** → 서버 canonicalization으로 `web_search`로 변경 | 완료 | “The 2024 Nobel Prize in Literature was awarded to the South Korean author Han Kang.” |

- Hermes 로그: `api_calls=2/4, budget=2/4, tool_turns=1`, `Turn ended reason=text_response`.
- 서버 로그 (Nobel): messages=2 prompt=3469 → `finish=tool_calls` (37 new tokens) → messages=4 prompt=1445, `tools_in_template=0` → `finish=stop` (21 tokens).
- **gate 없음**: 최종 서버 실행에는 `--force-web-search`도 `--drop-tools-after-result`도 쓰지 않았다. 첫 tool call은 SFT adapter가 [tools] schema를 보고 스스로 생성한 것이다.
- 초기 web_search 결과는 Hermes 캐시 히트였고, held-out Australia는 실제 검색 0.90초였다. 둘 다 Hermes tool 결과가 messages=4로 되돌아온 라운드트립을 확인했다.

## 다양한 방법론과 결과

| # | 방법 | 결과 |
|---|---|---|
| 0 | 기존 top24 + Qwen4 native tools (이전 보고) | 10개 요청 모두 tool_calls 0. 산문 “I will run web_search…”만 반복 |
| 1 | archived **LoRA40 adapter** | 문장은 유창해짐. “we need to use web_search tool.”라고 말만 함. 4조건 모두 tool_calls 0 |
| 2 | **thinking-high** (`enable_thinking=True, reasoning_effort=high`) | base/LoRA40 모두 0. 긴 `<think>` 후 이상한 문장으로 이어짐 |
| 3 | **짧은 system prompt** | 0. “I execute the web_search call…” 반복 |
| 4 | **few-shot tool-call 예시** | 0. 예시 문장을 이상하게 모방만 함 |
| 5 | **constrained prefill** (`<tool_call>…<parameter=query>`까지 강제) | LoRA40은 “Who won the 2024 Nobel Prize in Literature?”라는 정상 query를 채움. p(`<tool_call>`) at prompt = **0.00658** (top tokens: S/To/The/The/Final/I/Reason) |
| 6 | **server gate + LoRA40** (prefill query를 valid tool_call로 변환) | Hermes가 실제 web_search 실행 → 정답 Han Kang까지 **성공**. 다만 gate가 tool 결과 후 재발동해 루프 → `has_tool_result` 조건 추가 후 1회 성공. 후속 SFT로 대체 |
| 7 | **synthetic tool-call SFT** (LoRA40 초기화) | 성공. 아래 상세 |
| 8 | SFT 후 tool 결과 → 원 history 그대로 | `tool_calls=1`을 계속 반복 → Hermes iteration limit |
| 9 | SFT 후 tool schema를 template에서 숨김 | 여전히 `tool_calls=1` (학습된 habit이 schema 없이도 발생) |
| 10 | **post-tool context compaction**: 원 질문 + web 결과만 fresh user message로 | **최종 성공**. tool_calls 0, 정답. A/B/E 원 history는 calls=1, C/D fresh context는 calls=0·정답 |
| 11 | tool 이름 없이 자연어 질문만: “Who won the 2024 Nobel Prize in Literature?” | `<tool_call>`은 냈지만 이름이 **`search_files`** (존재하지 않는 tool). Hermes가 “tool does not exist” 에러 반환 → 무의미한 답 |
| 12 | **tool-name canonicalization** (옵션): unknown name에 `search`가 들어가고 web_search가 허용된 경우 web_search로 normalize | 자연어 질문도 **성공**. CANONICALIZED_TOOL search_files -> web_search, 정답 Han Kang |

### SFT 상세

- 데이터: synthetic 208 examples. 각 query에 template 4개, holdout query 4개 제외; exact 성공 prompt를 추가. 평균 prompt 615 tokens, answer 32 tokens. gold = Qwen4 native `<tool_call>` 형식의 `web_search({"query": ...})` assistant message. **no distillation**.
- schema: 성공한 Hermes 요청에서 캡처한 실제 `web_search`/`web_extract` schema 2개 (`research/qwen4_core/data/hermes_success_request.json`).
- 모델: top24 + LoRA40 adapter state(27,647,808 trainable params, 602 targets)에서 LoRA rank8/alpha16를 새로 wrap하고 이어서 학습.
- 학습: batch2, lr1e-4, 16 steps, answer-token CE only. loss 1.121(step1)→0.074(step5)→0.113(step10)→0.001(step16). 누적 551초.
- held-out “capital of Australia” check: BEFORE tool_calls 0 → **step10/16 tool_calls 1** (`web_search(query="capital of Australia")`).
- 실제 Hermes long-system prompt(3469 tokens): tool_calls 1, query “who won the 2024 Nobel Prize in Literature”.
- adapter: `results/qwen4_core/top24_tool_lora40_v1_adapters.pt` (55.8MB), metrics `top24_tool_lora40_v1.json`, log `research/qwen4_core/top24_tool_lora40_v1.log`.

## 최종 실행 상태

서버 실행 (현재 8091에서 실행 중):

```powershell
cd C:\looped
.venv-rocm\Scripts\python.exe -u servers\qwen4_top24_server.py --port 8091 `
  --adapters results\qwen4_core\top24_tool_lora40_v1_adapters.pt `
  --compact-after-tool-result --canonicalize-tool-names
```

같은 명령을 `servers/start_qwen4_top24_server.ps1`로 저장했다.

- Hermes config: `model.default=qwen4core-top24`, `provider=custom:qwen4core`, base_url `http://127.0.0.1:8091/v1`.
- `tools.tool_search.enabled`는 원래 auto였으나, 지금은 **off**로 두었다. auto면 Hermes가 `tool_search/tool_describe/tool_call` 3개 메타 툴만 보내고 실제 web_search schema가 없어, 이 SFT가 발동하지 않는다. 초기 Cale 3B 시절 설정과 달라진 점이다.
- `--compact-after-tool-result`: tool role 메시지가 있을 때는 원 tool_call history 대신 “Question: …\n\nWeb search result: …\n\nAnswer the question.” fresh prompt로 재구성한다. prompt는 1445 tokens로 줄고, 반복 호출 루프가 사라진다.
- `--canonicalize-tool-names`: SFT 모델이 가끔 `search_files` 같은 없는 도구명을 만들면, unknown 이름이 `search`를 포함하고 web_search가 있는 경우 web_search로 정규화한다. 자연어 질문 성공 경로가 이 옵션에 의존한다.
- `--force-web-search`(gate)는 남아 있지만 최종 실행에서는 꺼져 있다.
- Hermes config 백업: `servers/hermes_config_backup_pre_qwen4core.yaml` (원래 Cale 3B), `servers/hermes_config_with_provider_pre_default.yaml` (Qwen4 provider 추가 전 default). 테스트 기록 로그: `servers/hermes_qwen4_web_toolsft_compact_test.log`, `..._holdout_test.log`, `..._natural_test.log`.

## 재현 명령 (성공 경로)

```powershell
hermes.exe chat -q "Use the web_search tool to find the capital of Australia. Then report the answer." `
  --oneshot -Q -t web --max-turns 4 --run-budget 420 --ignore-rules
```

(기본 provider/model 사용. Hermes config에서 tool_search는 off; 서버는 위의 SFT adapter+compact로 실행.)

## 한계

- SFT는 **web_search만** 대상. web_extract·terminal·file·mcp 등 다른 툴은 미검증.
- 명시 cue가 없는 자연어 질문은 tool name을 `search_files`로 잘못 만든다. 현재는 server canonicalization(heuristic)이 보정한다. 임의의 tool routing을 학습한 것은 아니므로 다른 도구/질문 일반화는 미검증.
- post-tool compaction은 handcrafted heuristic이다. 여러 tool call/결과, multi-turn, 긴 웹 결과의 신뢰성은 추가 검증 필요.
- 이 adapter는 LoRA40에서 초기화했으므로 **최종 모델은 pure top24가 아니라 top24 + LoRA40 + tool-SFT adapter**다. tool-call SFT 16 step 후 triad/일반언어 정확도는 재측정하지 않았다.
- 초기 실패와 후속 성공의 차이를 분리하기 위해 tool-SFT는 gate 없이 검증했다. 초기 gate 성공은 보조 증거다.

## 파일

- new adapter: `results/qwen4_core/top24_tool_lora40_v1_adapters.pt`
- SFT code/data: `research/qwen4_core/train_tool_lora_top24.py`, `research/qwen4_core/data/hermes_success_request.json`, `research/qwen4_core/data/synthetic_websearch_tool_examples.json`
- 서버: `servers/qwen4_top24_server.py`
- 직접 방법론 결과: `servers/tool_variant_base.json`, `servers/tool_variant_lora40.json`, `servers/prefill_tool_lora40.json`, `servers/posttool_prompt_results.json`
- 최종 로그: `servers/qwen4_top24_server.log`, `servers/hermes_qwen4_web_toolsft_compact_test.log`, `servers/hermes_qwen4_web_toolsft_holdout_test.log`
- 자연어 canonicalization 전/후 로그: `servers/hermes_qwen4_web_toolsft_natural_test.log`, `servers/hermes_qwen4_web_toolsft_natural_canon_test.log`
