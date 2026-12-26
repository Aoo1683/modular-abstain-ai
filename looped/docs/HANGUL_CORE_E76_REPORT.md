# HANGUL-CORE E76: 대화 모듈 도구 저장소를 메인 ToolRegistry로 단일화

작성일: 2026-12-26 (KST), 새 지침 Round 73

## 0. 한 줄 결과

새 지침 2번 “단일 도구함”의 첫 단계로, `ToolSequenceDialogue`가 별도로
들고 있던 unary `seq_*` registry를 **Unified 메인 ToolRegistry로 병합**했다.
이제 모든 대화 모듈과 발명 도구 승격기가 같은 registry 객체를 공유한다.

### E76 확인

| 항목 | 결과 |
|---|---:|
| 병합 후 메인 도구 수 | **9** (기존 4 + seq5) |
| seq 도구가 메인 names에 존재 | True |
| toolseq.registry / composer.registry ↔ main | True / True |
| affine.tools ↔ main | True |
| d7.tools ↔ main | True |
| korean.tools ↔ main | True |
| program.tools ↔ main | True |
| program.promoter.registry ↔ main | True |
| 메인 registry로 seq_add1(0) 호출 | True (1) |
| toolseq 대화 `tool_sequence_solved` 정답 | True |

## 1. 구현

### tools.py

- `ToolRegistry.merge(other) -> tuple[str,...]`:
  - 다른 registry의 tool 설명·handler를 모두 옮김.
  - 이름 충돌은 ValueError로 거부.

### unified_dialogue.py

- `self.tools = build_default_registry(...)` 후
  `self.tools.merge(build_unary_tool_registry())`.
- `self.toolseq = ToolSequenceDialogue(registry=self.tools,
  tool_names=TOOL_NAMES, max_depth=3)`.
- 이로써 affine·D7·program·korean·toolseq·program promoter·composer 모두
  하나의 메인 registry를 사용.

## 2. 검증

`src/hangul_core/e76_single_toolbox_eval.py`
→ `results/hangul_core/e76_single_toolbox/summary.json`:

- 위 identity/도구 count/직접 호출/toolseq 대화 정답 모든 확인.
- 새 테스트: `test_unified_single_toolbox_is_shared_by_all_dialogues`.
- 전체 **156 passed**.

## 3. 한계

- registry 객체 단일화까지 완료; **trace 스키마·latency 계측은 아직 통일 전**.
- seq 도구는 E61의 unary 도구 5개; 이들은 main registry에 항상 들어있어
  도구 목록 설명이 길어짐.
- 개별 dialogue 테스트에서 직접 생성한 인스턴스는 여전히 자체 registry
  (Unified 밖 standalone 사용); 통합은 Unified 경로 기준.
- 도구 승격 임시 도구도 same registry지만 수명/정리 정책은 E60/E75 그대로.
- 전체156 tests.

## 4. 산출물

| 내용 | 경로 |
|---|---|
| registry merge | `src/hangul_core/tools.py` |
| Unified 단일 도구함 | `src/hangul_core/unified_dialogue.py` |
| E76 평가 | `src/hangul_core/e76_single_toolbox_eval.py` |
| E76 결과 | `results/hangul_core/e76_single_toolbox/summary.json` |
| 테스트 | `tests/test_hangul_core_unified_dialogue.py` (전체156 passed) |

