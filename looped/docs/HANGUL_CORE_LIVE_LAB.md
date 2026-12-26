# HANGUL-CORE LIVE LAB — 실시간 CUI 실험 대시보드

작성일: 2026-12-26 (KST)

## 무엇인가

E60 원자 프로그램 반증 대화 실험을 **실시간으로 보기 위한 터미널 CUI 창**이다.
새 결과 이론이 아니라 시각화용 재실행이다. 화면의 수치는 실제 대화 루프의
진행을 그대로 반영한다.

## 실행

가장 쉬운 방법 — 루트의 런처를 더블클릭(또는 cmd 실행):

```text
hangul_live_lab.cmd
```

또는 터미널에서:

```powershell
.venv-rocm\Scripts\python.exe -m hangul_core.live_lab
```

### 옵션

| 옵션 | 기본 | 설명 |
|---|---:|---|
| `--limit` | 200 | E60 700 타깃 중 앞에서 몇 개를 실행할지 (최대 700) |
| `--pace` | 0.03 | 타깃 1개당 시각화용 대기 초. 실험 수치와 무관 |
| `--snapshot PATH` | 없음 | 종료 시 최종 화면을 텍스트 파일로 저장 |
| `--no-screen` | False | 전체화면 지우기 대신 진행 로그를 흐르게 함 |

실행 중 `q` 또는 Ctrl+C로 중단할 수 있다.

## 화면 구성

```text
HANGUL-CORE · LIVE LAB
E60 원자 프로그램 반증 대화 · 앞 200/700 표본
상태 완료 / 경과 00:02
████████████████████████████████████████████  100.0%  200/200
solved 143   abstain 57   promoted 137   probes 616   applied 40

최근 완료 타깃
#200  solved  4  induced_rule_136
...

질문 제안 616    승격 137    도구 적용 40
q 또는 Ctrl+C로 종료 · 이 화면은 실시간 시각화이며 공식 결과 JSON은 별도
```

### 표시 항목

- **상태/경과 시간**: 준비 → 실행 중 → 완료/사용자 중지
- **진행률 바**: 완료 타깃 수 / 전체
- **solved**: 모든 생존 원자 프로그램 가설이 질문 답에 동의한 표본 수
- **abstain**: 답을 확정하지 못해 answer=None으로 보류한 표본 수
- **promoted**: 전체 함수까지 고유 확정되어 `induced_rule_N` 임시 도구로
  승격된 표본 수
- **probes**: 판별 질문(상태 다음은?) 수
- **applied**: 승격 도구로 “그 규칙으로 X 다음은?” 후속 질문을 실행해
  정답이 나온 수 (최대 40회)
- **최근 완료 타깃**: 최근 8개 표본의 결과·질문 수·승격 도구 이름
- **trace 카운터**: program_query_proposal / program_promotion /
  induced_rule_application

## 확인한 실행

- `--limit 3 --pace 0` snapshot: solved1·abstain2·promoted1·applied1
- `--limit 200 --pace 0` 예시:
  solved143·abstain57·promoted137·probes616·applied40.
  예시 snapshot: `results/hangul_core/live_lab/example_snapshot.txt`
- 스모크 3표본 snapshot: `results/hangul_core/live_lab/smoke_snapshot.txt`
- `tests/test_hangul_core_live_lab.py` 2개:
  - 대시보드 렌더 내용(진행률·지표·최근 행)
  - CLI 소규모 실행 후 snapshot 저장
- 전체 **159 passed** (LIVE LAB 추가 후 E78까지 포함).

## 한계

- **시각적 요소일 뿐** 추론 결과를 바꾸지 않는다. E60 공식 평가
  (`results/hangul_core/e60_program_dialogue/summary.json`)와 별개의
  재실행이며, `--limit<700`이면 공식 700표본과 수치가 다르다.
- 기본 `--limit 200`은 앞 200개만 실행한다(전체700보다 빠른 관람용).
  `--limit 700 --pace 0`으로 전체를 볼 수 있다.
- `--pace`는 보기 위한 지연이며 계산 속도·정확도와 무관.
- Windows Terminal/UTF-8 콘솔이 필요하다. rich가 설치돼 있어야 한다
  (`pip install -e .[ui]`, 현재 dev 환경에는 설치돼 있음).
- 런처 더블클릭은 새 cmd 창을 띄우지만, 창 자체를 강제로 만드는 것은
  사용자의 클릭/실행에 달려 있다.
- 진행 이력을 파일로 계속 저장하지 않는다. 마지막 화면 snapshot만 선택적 저장.
