# Hermes web_search 외 도구 검증 보고 (2026-12-26)

## 요약

top24 + tool-SFT v1에서 **web_search, terminal**은 동작했다. 나머지 도구들은 schema/args가 약했다. v1 위에 **multi-tool synthetic SFT v2**(16 steps, batch1)를 추가해 재검증했다.

**검증한 도구 중 end-to-end 통과: web_search, web_extract, terminal.**
**tool call·실행은 통과하지만 최종 답변 생성이 약함: read_file, write_file, search_files.**
**실패: todo_list(args), clarify(이 Hermes build에 tool schema 없음).**

## v2 이전(v1) 관찰

- `web_extract`: 호출은 했지만 `{"https": "<parameter=example.com>"}` → `urls` 필수 인자 누락 오류.
- `terminal`: `echo` 안전 명령으로 성공 (아래 참고).
- `read_file`: 절대경로가 `C:\looped`로 잘리거나 `{"read_file":"<parameter=...>"}`로 깨짐.
- `todo_list`: 인자 없이 `{}`만 호출 → 빈 목록 반환(추가 안 됨).
- `clarify`: `-t clarify`로도 tools=0. 이 Hermes에서 모델이 조작할 tool schema가 없음.
- 초기 `python -c` terminal 요청은 Hermes safety policy가 `BLOCKED` 처리했고 모델 인자도 `python -c`로 잘림 → 모델의 “42” 답은 실행 결과가 아니었음. 안전한 `echo QWEN4_tool_ok`는 실제 실행 성공.

## multi-tool SFT v2

- 초기 v1 adapter(`top24_tool_lora40_v1_adapters.pt`)에서 이어서 학습.
- 데이터 326개: web_search 208, web_extract 61, read_file 31, write_file 9, search_files 8, todo_list 4, terminal 5. 실제 Hermes 요청에서 캡처한 tool schema 사용.
- tool families를 16 step 동안 순환(batch1, lr1e-4), answer-token CE만. loss: web_extract .756→.114, read_file .328→.007, write_file .174→.055, search_files .080→.083, todo_list .786→.274, terminal .027→.004, web_search .001→.001.
- batch2 시도는 prompt 615(web)+1355(file) tokens를 함께 넣어 step2에서 HIP OOM. **batch1로 전환해 해결.**
- adapter: `results/qwen4_core/top24_multitool_lora_v2_adapters.pt` (55.8MB, 27,647,808 LoRA params, 602 targets).
- 학습/메트릭: `results/qwen4_core/top24_multitool_lora_v2.json`; log `research/qwen4_core/top24_multitool_lora_v2.log`.

## v2 실제 Hermes 결과

서버: `--adapters results/qwen4_core/top24_multitool_lora_v2_adapters.pt --compact-after-tool-result --canonicalize-tool-names`, Hermes default `qwen4core-top24`, `tool_search=off`.

| 도구 (toolset) | 모델이 생성한 call | Hermes 실행/결과 | 최종 답변 | 판정 |
|---|---|---|---|---|
| web_search (web) | `web_search(query="who won the 2024 Nobel Prize in Literature")` | 완료 | “Han Kang” | **통과** |
| web_extract (web) | `web_extract({"urls":"https://example.com"})` (허용된 string-coercion) | 완료, Example Domain content | “domain being used in documentation examples…” | **통과** |
| terminal (terminal) | `terminal({"command":"echo QWEN4_tool_ok"})` | exit_code 0, output `QWEN4_tool_ok` | “The exact output is `QWEN4_TOOL_OK`.” | **통과** |
| read_file (file) | `read_file({"path":"servers/tool_read_target.txt"})` | 완료, `1|FILE_READ_OK_7d3f` | `<|im_end|>` (실패) | 호출/실행은 통과, 최종답 실패 |
| write_file (file) | `write_file({"path":"servers/tool_write_target.txt","content":"QWEN4_write_ok"})` | 완료. 파일 실제 생성, 내용 `QWEN4_write_ok` | `<|im_end|>` | 호출/실행은 통과, 최종답 실패 |
| search_files (file) | `search_files({"pattern":"tool_read_target.txt"})` | 완료. 29 matches, 6491 chars | “matches” | 호출/실행은 통과, 최종답 빈약 |
| todo_list (todo) | `todo_list({"todos":["Qwen4 tool test"]})` | schema invalid item `{"id":"?","content":"(invalid item)"}` | 깨진 목록 | **실패** — `todos`는 id/content/status 객체 배열이어야 함 |
| clarify | tools=0 | 실행할 도구 없음 | `<|im_end|>` | 이 Hermes build에서 unavailable |

### Post-tool 답변 문제

read_file 성공 결과 JSON을 재료로 서버에 직접 post-tool prompt 4종을 시험:

- “Web search result: …” (현재 compaction 문구) → `<|im_end|>`
- “Tool result: …” → `<|im_end|>`
- “이미 도구가 성공적으로 실행됨. 다시 호출 금지” → 경로 문자열
- “Result: … Write the final answer only.” → 원시 결과 JSON

→ multi-tool SFT는 **tool-call 생성**을 일부 일반화했지만, tool 결과를 읽고 최종 답을 만드는 SFT는 별도로 필요하다. web_search는 v1 시절의 LoRA40 언어능력으로 compaction 답변이 가능했으나 file/web_extract 계열은 아직 final-answer가 불안정하다. (web_extract는 실제 요약까지 성공.)

## 한계 / 다음 작업

- 도구별 대표 질의 1개씩만 시험했다. 반복/다중 tool/multi-turn은 미검증.
- read_file/write_file/search_files는 도구 실행 자체는 성공하므로 “도구 호출 검증”은 통과지만, 사용자에게 결과 보고하는 end-to-end는 부분 통과.
- todo_list는 args 구조 학습이 부족. `todos` 객체 배열 예시를 늘리거나 structured decoding(constrained JSON)이 필요.
- `web_extract` urls는 array가 아니라 string으로 생성됐으나 Hermes가 관대하게 받아들였다. 표준 형태로는 아직 불완전.
- computer_use, memory, MCP(`cale-memory`), code_execution 등은 이번에 시험하지 않았다.

## 산출물

- v2 adapter: `results/qwen4_core/top24_multitool_lora_v2_adapters.pt`
- v2 metrics/log: `results/qwen4_core/top24_multitool_lora_v2.json`, `research/qwen4_core/top24_multitool_lora_v2.log`
- schemas: `research/qwen4_core/data/hermes_{success,file,todo,terminal}_request.json`
- 데이터 요약: `research/qwen4_core/data/multitool_examples_summary.json`
- Hermes 실험 로그: `servers/hermes_tool_{web_extract,file,terminal,todo,write_file,search_files}_*`와 `servers/qwen4_top24_server.log`
- 최종 서버 설정 스크립트: `servers/start_qwen4_top24_server.ps1` (v2 adapter)
