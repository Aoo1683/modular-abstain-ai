# modular-abstain-ai (Hangul-core)
Falsification-first micro-lab exploring modular AI from scratch: honest abstention, tool promotion, and active probing
# modular-abstain-ai

*(English README follows below.)*

사전학습된 오픈소스 LLM 백본에 의존하지 않고, **추론·지식·도구·언어 계층을 분리한 모듈형 AI**를 바닥부터 탐색하는 반증 우선(falsification-first) 실험 기록입니다. (E-CoRe 아이디어에 기반 하였습니다)

## 핵심 원칙
- **정직한 불확실성:** 근거가 부족하거나 모순이 생기면 억지로 답하지 않고 보류(`answer=None`)합니다.
- **검증과 도구 승격:** 실행 검증을 통과한 규칙만 임시 도구로 승격해 후속 탐색과 대화에서 재사용합니다.
- **실패 기록 유지:** 기각된 가설(예: 정보 없는 재계산 자기문답 루프 E66, E67)과 한계를 지우지 않고 그대로 남깁니다.

## 만든 사람과 작업 방식 (솔직한 고백)
저는 **문과, 코딩 모르는 비개발자**입니다. 코드를 직접 짤 줄은 모르지만, “모르는 건 모른다고 말하고, 검증된 것만 도구로 쌓아가는 분리형 AI를 만들어 보고 싶다”는 아이디어만 주고 AI가 다 하게 했습니다. 

이 저장소는 아래의 역할 분담으로 만들어졌습니다.
- **작성자(본인):** 전체 아이디어, 아키텍처 방향, 제약 조건, 실험 목표 설정 및 의사결정
- **ChatGPT & Gemini:** 아이디어 브레인스토밍, 구조 검토, 실험 결과 분석 및 방향 점검
- **DeepSeek:** 실제 코드 구현, 테스트 작성, 실험 실행 및 리포트 초안 작성

## 저장소 성격 및 유지보수 안내
- 이 프로젝트는 범용 챗봇이나 프로덕션 제품이 아닌 **개인 연구 노트·아카이브**입니다.
- 제가 코드를 직접 읽고 수정할 역량이 없어서 (정말 아이디어 빼곤 없는 사람이라) **별도의 이슈 대응이나 PR 유지보수는 진행하지 않습니다.**
- 아이디어와 실패 기록이 흥미로우시다면 **MIT 라이선스** 하에 자유롭게 포크(Fork)해 확장하셔도 됩니다.

---

# modular-abstain-ai (English)

A falsification-first micro-lab exploring a **modular AI architecture** from scratch—decoupling reasoning, knowledge, tools, and language I/O—**without relying on pretrained open-source LLM backbones**.

## Core Principles
- **Honest Abstention:** When evidence is insufficient or contradictory, the system abstains (`answer=None`) instead of guessing.
- **Verified Tool Promotion:** Only rules that pass execution verification are promoted into reusable tools.
- **Keeping Failed Runs:** Rejected hypotheses (e.g., self-questioning loops without new information gain in E66 and E67) and current limitations are recorded as-is rather than deleted.

## About the Author & How This Was Built
I come from a **humanities background and do not know how to code **. I started this project simply because I had an idea—*"what if an AI refuses to bluff when it doesn't know, and only promotes verified rules into tools?"*—and wanted to see how far it could go.

Roles in this project:
- **Author (Me):** Core ideas, architectural direction, constraints, experiment goals, and decision-making
- **ChatGPT & Gemini:** Idea brainstorming, architectural critique, and analyzing experiment results
- **DeepSeek:** Actual code implementation, writing tests, running experiments, and drafting reports

## Repository Status & Maintenance
- This is a **personal research notebook and experiment archive**, not a general-purpose chatbot or production product.
- Because I cannot reliably review or patch code myself, **active issue handling and PR maintenance are not provided.**
- Feel free to **fork** and build upon any of the ideas, structures, or failure logs under the **MIT License**.
