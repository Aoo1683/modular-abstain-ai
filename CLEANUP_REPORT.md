# GitHub 추적 정리 감사 — modular-abstain-ai

- 감사일: 2026-12-26 (KST)
- 저장소: `C:\GitUPload\modular-abstain-ai` (GitHub `Aoo1683/modular-abstain-ai`, `main`)
- 정리 전 HEAD: `91a3d27ca880c799e7965cf8e1034761dd4ec84a` (README 온라인 수정 반영 후)
- 원본 `C:\looped`: 읽기만 했고 수정·삭제하지 않음
- 원칙: **로컬 파일은 그대로 두고 Git 추적만 해제**했다. `git rm --cached`만 사용했으며 작업 폴더의 파일은 하나도 지우지 않았다.
- 반영 상태: 이 문서가 포함된 정리 커밋을 **로컬 `main`에 생성**했다. GitHub `origin/main`은 아직 `91a3d27`이다. 현재 로그인 계정이 `seolganghong-eng`이고 이 저장소의 권한이 READ뿐이라 `git push origin main`은 403으로 거부됐다. 쓰기 권한이 있는 계정으로 GitHub 로그인 후 그 명령을 실행하면 된다.

## 요약

| 구분 | Git 추적 파일 수 | 크기 |
|---|---:|---:|
| 정리 전 | 1,112 | 195.43 MiB |
| 이번에 추적 해제 | 375 | 162.76 MiB |
| 정리 후 (새 감사 문서 2개 포함) | 739 | 32.71 MiB |

- Git이 추적하는 용량이 약 **83.3%** 줄었다.
- 전체 375개 파일의 정확한 경로·크기 목록: [`CLEANUP_UNTRACKED_FILES.tsv`](CLEANUP_UNTRACKED_FILES.tsv)
- `looped/.gitignore`에 같은 패턴을 추가해 다시 실수로 올라가지 않게 했다.
- **과거 커밋에는 해당 파일들이 그대로 남아 있다.** 이번 작업은 최신 `main` 트리에서 빠지게 한 것이며, GitHub 이력까지 지운 것은 아니다(맨 아래 참고).

## 1. 이번에 Git 추적에서 뺀 것 (375개, 162.76 MiB)

| 분류 | 파일 수 | 크기 | 경로/패턴 | 왜 굳이 올리지 않아도 되는가 |
|---|---:|---:|---|---|
| 모델 체크포인트·LoRA 어댑터 | 125 | 161.00 MiB | `looped/**/*.pt` | 재학습으로 다시 만들 수 있는 이진 산출물. 실험 수치·보고서는 JSON/CSV/MD에 그대로 남아 있다. 가장 큰 두 어댑터(각 53.2 MiB)가 이 중 106.3 MiB를 차지한다. |
| 원시 실행·테스트 로그 | 230 | 1.12 MiB | `looped/**/*.log` | 학습·평가 stdout과 서버 테스트 로그. 결과 수치는 `results/**/*.json`·`*.csv`와 보고서에 남아 있다. 39개 로그에는 로컬 PC 절대경로(`C:\Users\...` 등)가 들어 있고, `research/qwen4_core/top48_inmem.log`는 0바이트다. |
| 서버 실험 스크래치 | 16 | 0.18 MiB | 아래 항목 | 실행에는 필요 없는 로컬 설정 백업·수동 질의·마지막 요청 덤프. |
| 중복·미참조 파일 | 4 | 0.44 MiB | 아래 항목 | 같은 내용이 두 번 들어 있거나 문서에서 쓰지 않는 스냅샷. |

### 1-1. 서버 실험 스크래치 (16개, 193,627 bytes)

- `looped/servers/hermes_config_backup_pre_qwen4core.yaml` (137,461 bytes)
- `looped/servers/hermes_config_with_provider_pre_default.yaml` (6,964 bytes)
  - 로컬 Hermes 설정 백업이다. 실제 API 키는 없고 `api_key: local` placeholder만 있다.
- `looped/servers/query_*.txt` — 수동 질의 메모 11개 (합계 1,101 bytes):
  `query_clarify.txt`, `query_file_read.txt`, `query_file_read2.txt`, `query_search_files.txt`, `query_terminal.txt`, `query_terminal2.txt`, `query_todo.txt`, `query_todo2.txt`, `query_web_extract.txt`, `query_websearch_regress.txt`, `query_write_file.txt`
- `looped/servers/tool_read_target.txt` (22 bytes), `looped/servers/tool_write_target.txt` (14 bytes)
- `looped/servers/qwen4_top24_last_request.json` (48,065 bytes) — 마지막 요청 덤프

### 1-2. 중복·미참조 파일 (4개, 466,061 bytes)

- `looped/research/qwen4_core/data/blimp_anaphor_number_agreement.jsonl` (451,861 bytes)
  `looped/research/minimal_core/data/anaphor_number_agreement.jsonl`과 내용이 완전히 같다(SHA-1 동일). 뒤쪽 원본은 유지한다.
- `looped/results/qwen4_core/router_calibration_summary.json` (8,434 bytes)
  `looped/research/qwen4_core/router_calibration.json`과 내용이 완전히 같다(SHA-1 동일). 뒤쪽 원본은 유지한다.
- `looped/results/hangul_core/live_lab/launcher_snapshot.txt` (2,823 bytes)
- `looped/results/hangul_core/live_lab/smoke_screen_snapshot.txt` (2,943 bytes)
  - 문서가 예시로 링크하는 `example_snapshot.txt`·`smoke_snapshot.txt`는 유지했다.

### 1-3. `.pt` 구성 요약

- `looped/results/qwen4_core/*_adapters.pt` 2개 — 106.35 MiB
  (`top24_multitool_lora_v2_adapters.pt`, `top24_tool_lora40_v1_adapters.pt`)
- `looped/results/hangul_core/**/*.pt` 106개 — 42.9 MiB
- 그 밖의 `looped/results/**/*.pt` 13개 — 7.25 MiB
- `looped/research/qwen4_core/**/*.pt` 4개 — 4.5 MiB
  (`cal_checkpoint/hidden.pt`, `cal_checkpoint/counts.pt`, `router_calibration.pt`, `dummy_cal.pt`)

전체 경로 목록은 [`CLEANUP_UNTRACKED_FILES.tsv`](CLEANUP_UNTRACKED_FILES.tsv)에 있다.

## 2. 아직 Git에 추적 중이지만 "검토 후보"인 것 (이번에는 손대지 않음)

| 후보 | 파일 수 | 크기 | 설명 |
|---|---:|---:|---|
| 공개 벤치마크 원본 데이터 | 10 | 6.79 MiB | 외부에서 구한 데이터다. 다만 평가 스크립트들이 이 경로를 바로 읽고, 새 클론에서도 재현되도록 남겨 두었다. |
| 같은 토크나이저 JSON 중복 | 12 | 54.8 KiB | `results/rlt_ko_pilot/color_bpe`·`results/rlt_depth_loop_pilot/color_bpe`의 `*.tokenizer.json` 12개가 모두 같은 내용(각 4,678 bytes)이다. 파일별 경로를 코드가 그대로 쓰므로 이번에는 두었다. |

공개 벤치마크 원본 데이터 목록(모두 `looped/` 아래):

- `research/qwen4_core/data/gsm8k_train_full.json` (4.17 MB)
- `research/qwen4_core/data/gsm8k_test60.json` (34,178 bytes)
- `research/qwen4_core/data/gsm8k_train200.json` (114,174 bytes)
- `research/qwen4_core/data/piqa_valid.jsonl` (497,767 bytes)
- `research/qwen4_core/data/piqa_valid_labels.lst` (5,514 bytes)
- `research/minimal_core/data/anaphor_number_agreement.jsonl`
- `research/minimal_core/data/determiner_noun_agreement_1.jsonl`
- `research/minimal_core/data/principle_A_case_1.jsonl`
- `research/minimal_core/data/regular_plural_subject_verb_agreement_1.jsonl`
- `research/minimal_core/data/wh_island.jsonl`

이 밖에 `results/rlt_stabilize`의 큰 JSON(약 17 MiB) 등 실험 원자료는 "결과 수치" 자체이므로 유지한다.

## 3. 이미 Git 밖이던 로컬 캐시 (지우지 않고 그대로 둠)

저장소 폴더(`C:\GitUPload\modular-abstain-ai\looped`)에는 `__pycache__`·`*.egg-info`가 200개(2.49 MiB) 들어 있지만, 기존 `.gitignore`가 이미 제외하고 있어 **GitHub에 올라간 적이 없고 이번 커밋과도 무관하다.** 로컬에서도 삭제하지 않았다.

| 위치 | 파일 수 | 크기 |
|---|---:|---:|
| `looped/src/hangul_core/__pycache__/` | 124 | 1.06 MiB |
| `looped/tests/__pycache__/` | 41 | 0.96 MiB |
| `looped/src/ecore_lite/__pycache__/` | 17 | 0.31 MiB |
| `looped/research/qwen4_core/__pycache__/` | 9 | 0.12 MiB |
| `looped/research/minimal_core/__pycache__/` | 2 | 0.02 MiB |
| `looped/servers/__pycache__/` | 2 | 0.03 MiB |
| `looped/src/ecore_lite.egg-info/` | 5 | 0.00 MiB |

이 캐시들을 실제로 디스크에서 지우는 것은 별도 승인 후에 하는 게 좋다고 판단해 손대지 않았다.

## 4. 유지한 것

- 코드: `looped/src/` 147개, `looped/tests/` 41개
- 문서: `looped/docs/` 95개, `looped/README.md`, 루트 README/LICENSE
- 설정·지식·스크립트: `looped/pyproject.toml`, `looped/knowledge/` 5개, `looped/scripts/` 2개, `hangul_live_lab.cmd`
- 결과 증거: `looped/results/` 374개(주로 `summary.json`, `*.csv`, 그림 PNG) 및 `looped/research/` 57개(실험 스크립트와 자체 생성 데이터)
- 실행 코드: `looped/servers/qwen4_top24_server.py`, `start_qwen4_top24_server.ps1`, 실험 테스트 스크립트 3개와 그 결과 JSON

정리 후 남은 디렉터리별 파일 수는 `results` 374, `src` 147, `docs` 95, `research` 57, `tests` 41, `servers` 10, `knowledge` 5, `scripts` 2, `looped/` 최상위 4개, 루트 기존 2개다. 여기에 이 감사 문서 2개(`CLEANUP_REPORT.md`, `CLEANUP_UNTRACKED_FILES.tsv`)가 더해져 최종 739개다.

## 5. 주의할 점

- **문서에는 `.pt`·`.log` 파일 경로가 여전히 적혀 있다.** 이제 새 클론의 그 경로에는 파일이 없지만, 로컬 `C:\looped`에는 그대로 있으므로 현재 작업 환경은 바뀌지 않는다. 재현에 해당 산출물이 꼭 필요하면 로컬 파일을 쓰거나 재학습하면 된다.
- **GitHub 히스토리에는 남아 있다.** 정리 전 커밋 `91a3d27`(및 `0f87896`)에는 이 파일들이 들어 있다. GitHub에서 흔적까지 완전히 없애려면 히스토리 재작성 + force push가 필요하고, 이번에는 하지 않았다. 이미 공개된 저장소라면 단순 삭제 커밋은 "최신본에서 빠짐"일 뿐 "유출물 회수"가 아니다.
- 되돌리려면 `git add -f <경로>` 후 커밋하면 된다. 로컬 파일이 남아 있어 복원 자체는 간단하다.
- 이 감사 이후에 `C:\looped`에서 진행된 새 실험 파일(E79/E80 등)은 이번 정리 대상이 아니며, 저장소에는 반영하지 않았다.
