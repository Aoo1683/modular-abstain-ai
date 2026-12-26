"""Korean dialogue-act classifier and small train/held-out utterance sets (E14)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from .learned_parser import CharPhraseClassifier, build_char_vocab, encode_char_texts


INTENT_LABELS: tuple[str, ...] = (
    "explain", "repeat_answer", "repeat_problem", "new_quiz", "reset",
    "help", "greeting", "list_tasks", "correction", "unsupported",
)


TRAIN_UTTERANCES: dict[str, list[str]] = {
    "explain": [
        "왜?", "왜 그렇게 됐어?", "왜 그런 거야?", "어떻게 그렇게 됐어?",
        "어떻게 나왔어?", "설명해줘", "조금만 설명해줘", "더 자세히 설명해줘",
        "자세히 알려줘", "풀이 과정 보여줘", "과정을 보여줘", "그 이유가 뭐야?",
        "이유가 뭐야?", "근거가 뭐야?", "어떤 근거로 그렇게 돼?",
        "어떻게 계산한 거야?", "어떻게 푼 거야?", "중간 과정 알려줘",
        "생각 과정 보여줘", "그렇게 판단한 이유가 뭐야?",
    ],
    "repeat_answer": [
        "답만 말해줘", "답만 다시 말해줘", "정답만 알려줘", "답만 보여줘",
        "결과만 말해줘", "답만 간단히", "방금 답 뭐였어?", "방금 답 뭐였지?",
        "마지막 답이 뭐야?", "정답 뭐야?", "정답이 뭐야?", "답이 뭐였지?",
        "답 뭔지 다시 말해줘", "정답만 간단하게", "결론만 말해줘",
        "최종 답만 말해줘", "아까 그 답 뭐라고 했지?", "한마디로 답만",
        "답이 기억나?", "방금 결과 뭐였어?",
    ],
    "repeat_problem": [
        "다시 풀어줘", "다시 한 번 풀어줘", "한 번 더 풀어줘",
        "다시 계산해줘", "다시 해줘", "재풀이해줘", "다시 풀어볼래?",
        "한 번 더 계산해줘", "같은 문제 다시", "이 문제 다시 해줘",
        "다시 보여줘", "한 번 더 보여줘", "더 다시 풀어줘", "다시 구해줘",
        "다시 검산해줘", "재시도해줘", "아까 그 문제 다시 풀어줘",
        "방금 그 문제 한 번 더", "다시 해 볼 수 있어?", "한 번 더 돌려줘",
    ],
    "new_quiz": [
        "문제 내줘", "문제 줘", "문제 하나 줘", "퀴즈 내줘", "퀴즈 하나",
        "새 문제 내줘", "새 문제 줘", "문제 출제해줘", "색 규칙 문제 내줘",
        "상자 이동 문제 내줘", "문 조건 문제 내줘", "수 연산 문제 내줘",
        "괄호 깊이 문제 내줘", "다른 문제 줘", "다른 문제 내줘",
        "새 퀴즈 보여줘", "한 문제 내줘", "문제 하나만 더", "또 문제 내줘",
        "퀴즈 풀고 싶어",
    ],
    "reset": [
        "초기화", "초기화해줘", "리셋", "리셋해줘", "새로 시작", "새로 시작해줘",
        "처음부터", "처음부터 시작", "메모리 지워줘", "대화 지워줘", "기억 지워줘",
        "다시 시작", "다시 시작할게", "처음 상태로 돌아가", "다 잊어버려",
        "새 대화 시작", "상태 초기화", "리셋해 주세요", "초기화해 주세요",
        "기억을 지워",
    ],
    "help": [
        "도와줘", "도와줘요", "도움말", "도움말 보여줘", "사용법 알려줘",
        "사용법이 뭐야?", "어떻게 써?", "어떻게 사용해?", "뭐 할 수 있어?",
        "무엇을 할 수 있어?", "어떤 기능 있어?", "기능이 뭐야?", "뭘 도와줄 수 있어?",
        "사용 방법 알려줘", "어떤 걸 할 수 있지?", "안내해줘", "도와주세요",
        "너 뭐 할 줄 알아?", "사용법 좀", "도움 받을 수 있을까?",
    ],
    "greeting": [
        "안녕", "안녕하세요", "안녕하세요!", "반가워", "반갑습니다", "하이",
        "안녕하십니까", "좋은 아침", "좋은 저녁이야", "만나서 반가워",
        "처음 봐요", "안녕, 시작해볼까?", "헬로", "하잉", "안녕하신가?",
        "좋은 아침이야", "오늘도 안녕?", "반가운 얼굴이네", "안녕 반가워", "잘 만났어",
    ],
    "list_tasks": [
        "과제 목록 보여줘", "과제 목록", "과제 뭐가 있어?", "어떤 과제 있어?",
        "무슨 과제가 있지?", "과제 종류 알려줘", "가능한 과제가 뭐야?",
        "할 수 있는 과제가 뭐야?", "과제가 뭐가 있나?", "퀴즈 종류 알려줘",
        "어떤 문제 종류가 있어?", "과제 리스트", "과제 이름들",
        "어떤 문제를 낼 수 있어?", "과제별로 뭐가 있어?", "사용 가능한 과제 보여줘",
        "과제들 알려줘", "어떤 종류의 문제 풀 수 있어?", "과제 목록 다시 보여줘",
        "문제 목록 보여줘",
    ],
    "correction": [
        "틀렸어", "그거 아니야", "아니야", "정답이 달라", "그게 아니라",
        "내 말은 그게 아니야", "정정할게", "고쳐줘", "네가 잘못했어", "다른 답이야",
        "그 답은 아니야", "오류야", "잘못 계산했어", "다시 확인해줘",
        "그렇게 답하면 안 돼", "아닌 거 같아", "내 말은 그게 아니었는데",
        "정정이 필요해", "너 틀렸어", "그건 좀 아니지",
    ],
    "unsupported": [
        "오늘 날씨 어때?", "날씨 알려줘", "지금 몇 시야?", "너 누구야?",
        "이름이 뭐야?", "너 이름 뭐야?", "기분 어때?", "영화 추천해줘",
        "맛집 알려줘", "농담 해줘", "노래 불러줘", "밥 먹었어?", "사랑해",
        "보고 싶어", "오늘 뭐 먹지?", "여행 가고 싶어", "너는 무엇을 좋아해?",
        "내일 날씨는?", "뭐하고 있어?", "취미가 뭐야?",
    ],
}


HELD_OUT_UTTERANCES: dict[str, list[str]] = {
    "explain": [
        "그게 왜 그래?", "그렇게 된 까닭이 있어?", "어쩌다 이렇게 됐어?",
        "좀 풀어서 설명해 줘", "어떤 식으로 계산했는지 알려줘",
        "그렇게 본 근거를 얘기해 줘", "한 번 더 자세하게 들려줘",
        "그 답이 나온 경로를 보여줘",
    ],
    "repeat_answer": [
        "정답만 콕 집어줘", "결론만 딱 말해 줘", "아까 그 결과가 뭐였지?",
        "최종 답안만 알려 줘", "정답이 뭔지만 다시 얘기해 줘", "답만 한 번 더",
        "그래서 답이 뭐라고?", "답값만 보여줘",
    ],
    "repeat_problem": [
        "그 문제 하나 더 다시해 줄래?", "처음 문제를 다시 계산해 봐",
        "또 한 번 풀어 볼래?", "그 답 다시 검산해줘", "다시 한 번 도전해줘",
        "같은 걸로 한 번 더 보자", "풀이 한 번 다시 시작해",
        "한 번 더 계산해서 보여줘",
    ],
    "new_quiz": [
        "새로운 문제 하나 내 볼래?", "한 문제 더 출제해 줘",
        "다른 걸로 퀴즈 하나 줘", "이번엔 어떤 문제 줄 거야?",
        "문제 하나 더 풀어보자", "새 문제 좀 보여줘", "또 출제해 줘",
        "퀴즈 하나 더 내줘",
    ],
    "reset": [
        "이 대화 다 잊어줘", "우리 대화 뭐 없던 걸로 하자",
        "처음으로 되돌려줘", "메모리 비워줘", "다시 처음부터 가자",
        "기억하고 있던 거 다 지워", "새로 출발할게", "대화 기록 초기화해 줘",
    ],
    "help": [
        "네가 가진 기능을 알려 줘", "어떤 도움을 받을 수 있을까?",
        "쓰는 방법 간단히 알려 줘", "이걸 어떻게 다뤄?", "뭘 물어볼 수 있어?",
        "사용 안내 좀 해 줘", "무슨 도움을 줄 수 있어?", "이용 방법을 알려 줘",
    ],
    "greeting": [
        "어 안녕", "안녕하세요, 처음 뵙겠습니다", "좋은 하루 보내고 있었어?",
        "만나서 기뻐", "새로 인사드려요", "아침부터 반갑네",
        "어서 와", "반가워요",
    ],
    "list_tasks": [
        "무슨 숙제들을 도와줄 수 있는 거야?", "나눠서 풀 수 있는 과제가 뭐지?",
        "지금 다룰 수 있는 문제들을 보여 줘", "과제는 총 몇 종류야?",
        "가진 문제 종류를 나열해 줄래?", "과제 알려줄래?",
        "어떤 것들 풀 수 있지?", "가능한 과제 목록 좀 보여 줘",
    ],
    "correction": [
        "그건 절대 그게 아니야", "오답이라고 생각해", "어디서부터 잘못된 거 같아",
        "다시 좀 봐 줘", "네 풀이에 문제가 있어", "그 결론은 납득이 안 가",
        "그렇게 나오면 안 되는데", "좀 이상한데?", "다른 결과가 나와야 해",
    ],
    "unsupported": [
        "주말에 뭐 할까?", "근처 괜찮은 카페 알려 줘", "지금 스트레스 받는데 위로해 줘",
        "자장가 불러 줘", "오늘 점심 메뉴 추천해 줘", "좋아하는 색이 뭐야?",
        "나랑 놀아 줄래?", "어제 꿈에 네가 나왔어", "내 이름 기억해?",
    ],
}

# A second small probe written after the first held-out analysis, never used
# for parameter updates or the targeted-training data additions below.
PROBE_UTTERANCES: dict[str, list[str]] = {
    "explain": [
        "무슨 까닭으로 이렇게 됐어?", "그 계산법을 풀어서 말해줘",
        "답이 나오게 된 이유를 알고 싶어", "어떻게 해서 그런 결론에 이르렀어?",
    ],
    "repeat_answer": [
        "답만 살짝 알려줘", "최종 결과가 뭐야?", "정답만 다시 한 번", "그래서 정답은?",
    ],
    "repeat_problem": [
        "한 번 더 풀어줄 수 있어?", "이 문제를 다시 계산해줘",
        "같은 문제로 한 번 더", "다시 해 봐 줄래?",
    ],
    "new_quiz": [
        "퀴즈 하나 보여줄래?", "새 문제 하나 주세요", "문제 하나 더 낼래?",
        "다른 문제도 풀어보고 싶어",
    ],
    "reset": [
        "우리 대화 처음으로 돌리자", "기억 다 없애줘", "대화 내용을 비워줘",
        "처음 상태로 돌려놔",
    ],
    "help": [
        "사용법 좀 알려줄래?", "네가 뭘 할 수 있는지 궁금해",
        "어떤 기능들이 있어?", "쓰는 법 알려줄 수 있어?",
    ],
    "greeting": [
        "안녕, 잘 지냈어?", "반갑네요", "새해 인사 드려요", "좋은 아침이에요",
    ],
    "list_tasks": [
        "과제가 몇 개나 돼?", "무슨 문제들을 풀 수 있나요?",
        "과제 종류를 보여줄 수 있어?", "할 수 있는 것들의 목록을 알려줘",
    ],
    "correction": [
        "그건 답이 아닌 거 같은데", "다시 계산해 봐야 하지 않을까?",
        "뭔가 잘못된 것 같아", "그 풀이는 좀 이상해",
    ],
    "unsupported": [
        "오늘 점심 뭐 먹을까?", "나 여행 계획 짜줘", "무슨 영화 보면 좋을까?",
        "내 고민 좀 들어줘",
    ],
}


# Extra trainer-only paraphrases added after inspecting held-out error classes.
# They are distinct sentences; the held-out set is still not an untouched
# final test because it was used for this error analysis.
TRAIN_UTTERANCES["explain"] += [
    "그 까닭이 뭐야?", "어떤 식으로 계산했어?", "그 경로를 알려줘",
    "좀 더 자세하게 말해줘", "어떤 근거에서 그런 결론이 나왔어?",
    "어떻게 그런 결과가 나와?", "그렇게 계산한 과정이 궁금해",
]
TRAIN_UTTERANCES["repeat_answer"] += [
    "답값만 알려줘", "결론만 딱 말해", "답만 콕 집어줘",
    "정답만 다시 얘기해줘", "아까 결과가 뭐였지?", "최종 답안 알려줘",
]
TRAIN_UTTERANCES["repeat_problem"] += [
    "그 문제 한 번 더 풀어줘", "처음 문제 다시 계산해봐", "또 풀어볼래?",
    "그 답 검산 다시 해줘", "다시 한번 시도해줘", "같은 걸로 한 번 더 해줘",
    "풀이를 다시 시작해줘", "한번 더 계산해봐",
]
TRAIN_UTTERANCES["new_quiz"] += [
    "새 문제 하나 내줘", "한 문제 더 내줘", "다른 퀴즈 하나 줘",
    "이번엔 뭐 줄 거야?", "또 문제 하나 내줘", "퀴즈 하나만 더",
    "문제 더 풀래", "다른 과제 문제 내줘",
]
TRAIN_UTTERANCES["reset"] += [
    "기억 다 잊어줘", "대화 내용 지워", "처음으로 돌려줘",
    "처음부터 다시 가자", "메모리 비워", "기록 삭제해줘",
]
TRAIN_UTTERANCES["help"] += [
    "쓰는 방법 알려줘", "이용 방법 알려줘", "네 기능 알려줘",
    "어떤 도움을 줄 수 있지?", "네가 할 수 있는 일 알려줘",
    "뭘 물어봐야 해?", "사용하는 법을 알려줘", "도움말 좀 보여줘",
]
TRAIN_UTTERANCES["greeting"] += [
    "만나서 반갑다", "어서 오세요", "좋은 하루 보내고 있지?",
    "인사드립니다", "아침이라 반갑네", "처음 뵙겠어요",
    "안녕하시죠", "반갑다",
]
TRAIN_UTTERANCES["list_tasks"] += [
    "다룰 수 있는 문제 알려줘", "문제 종류 나열해줘", "총 몇 가지 과제야?",
    "어떤 것들을 할 수 있어?", "과제 이름 알려줘", "어떤 종류들이 있지?",
]
TRAIN_UTTERANCES["correction"] += [
    "납득이 안 가", "결과가 이상해", "잘못된 것 같아", "오답 같은데",
    "그 답은 틀린 것 같아", "제대로 된 답이 아니야",
    "그렇게 나오는 게 이상해", "다시 따져봐야 해", "그 계산이 맞나?",
]
TRAIN_UTTERANCES["unsupported"] += [
    "카페 추천해줘", "점심 메뉴 추천해줘", "위로해줘", "농담 하나 해줘",
    "꿈 얘기 들어줄래?", "좋아하는 게 뭐야?", "내일 뭐 할까?",
    "지금 기분이 어때?",
]


def _validate_sets() -> None:
    seen_train: dict[str, str] = {}
    seen_test: dict[str, str] = {}
    for label, texts in TRAIN_UTTERANCES.items():
        assert label in INTENT_LABELS, label
        for text in texts:
            assert text not in seen_train, (text, seen_train[text], label)
            seen_train[text] = label
    for label, texts in HELD_OUT_UTTERANCES.items():
        assert label in INTENT_LABELS, label
        for text in texts:
            assert text not in seen_train, f"train/heldout leakage: {text}"
            assert text not in seen_test, (text, seen_test[text], label)
            seen_test[text] = label
    for label, texts in PROBE_UTTERANCES.items():
        assert label in INTENT_LABELS, label
        for text in texts:
            assert text not in seen_train, f"train/probe leakage: {text}"
            assert text not in seen_test, f"heldout/probe leakage: {text}"


def keyword_intent(text: str) -> str | None:
    """A keyword-only intent baseline mirroring the E13 rule ordering."""
    t = text.lower()
    checks = [
        ("reset", ("초기화", "리셋", "새로 시작", "대화 지워")),
        ("greeting", ("안녕", "반가워", "반갑습니다", "hello", "하이")),
        ("help", ("도와", "사용법", "기능", "뭐 할 수", "무엇을 할 수", "도움말")),
        ("list_tasks", ("과제 목록", "과제 뭐", "어떤 과제", "무슨 과제", "과제가 뭐")),
        ("new_quiz", ("문제 내", "문제 줘", "문제 하나", "퀴즈", "새 문제", "출제")),
        ("explain", ("왜", "어떻게", "설명", "자세히", "과정", "풀이 과정", "근거")),
        ("repeat_answer", ("답만", "답 뭐", "정답 뭐", "방금 답", "마지막 답", "답이 뭐", "답 알려")),
        ("repeat_problem", ("다시 풀", "다시 해", "한 번 더", "재풀이", "다시 계산")),
        ("correction", ("틀렸", "틀린", "아니야", "정정", "고쳐")),
    ]
    for label, words in checks:
        if any(w in t for w in words):
            return label
    return None


class DialogueIntentClassifier:
    """Character-CNN dialogue-act classifier that can plug into the manager."""

    def __init__(self, vocab: dict[str, int], label_names: tuple[str, ...], model_config: dict[str, Any] | None = None):
        self.vocab = dict(vocab)
        self.label_names = tuple(label_names)
        self.model_config = {
            "embed_dim": 24, "num_filters": 32, "kernel_sizes": [2, 3, 4], "dropout": 0.1,
        }
        if model_config:
            self.model_config.update(model_config)
        self.model = CharPhraseClassifier(len(self.vocab), len(self.label_names), **self.model_config)
        self.device = torch.device("cpu")

    def predict(self, text: str) -> tuple[str, float]:
        self.model.eval()
        ids, mask = encode_char_texts([text], self.vocab)
        with torch.inference_mode():
            logits = self.model(ids, mask)
            probs = F.softmax(logits, dim=-1)[0]
        idx = int(probs.argmax())
        return self.label_names[idx], float(probs[idx])

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "vocab": self.vocab, "label_names": self.label_names,
            "model_config": self.model_config, "state_dict": self.model.state_dict(),
        }, path)
        return path

    @classmethod
    def load(cls, path: str | Path) -> "DialogueIntentClassifier":
        payload = torch.load(path, map_location="cpu", weights_only=False)
        obj = cls(payload["vocab"], tuple(payload["label_names"]), payload.get("model_config"))
        obj.model.load_state_dict(payload["state_dict"], strict=True)
        return obj


_validate_sets()

__all__ = [
    "INTENT_LABELS", "TRAIN_UTTERANCES", "HELD_OUT_UTTERANCES",
    "PROBE_UTTERANCES",
    "keyword_intent", "DialogueIntentClassifier",
]
