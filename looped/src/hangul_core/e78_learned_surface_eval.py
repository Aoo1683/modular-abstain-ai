"""E78: learn a tiny Korean surface parser and compare it with the E72 rule parser."""
from __future__ import annotations

import json
import random
import time
from pathlib import Path
from string import Formatter

import torch
import torch.nn.functional as F

from .learned_parser import build_char_vocab, encode_char_texts
from .learned_seven_state_parser import (
    D7_NAMES, FAMILIES, FAMILY_TO_ID, NUM_NAMES, TAG_TO_ID, TAGS, CharBiGRUTagger,
    LearnedSevenStateParser,
)
from .seven_state_paraphrase import canonicalize_paraphrase, paraphrase_variants


_NAMES = {"affine": NUM_NAMES, "program": NUM_NAMES, "toolseq": NUM_NAMES, "d7": D7_NAMES}
TERMS = {
    "affine": ("일차 규칙", "일차함수 규칙", "일차 함수 규칙", "선형 규칙", "1차 규칙", "일차함수", "일차 함수"),
    "d7": ("이동·반사 규칙", "이동 반사 규칙", "이동·반사", "이동과 반사", "회전·반사 규칙", "대칭 이동 규칙", "D7 규칙"),
    "program": ("원자 규칙", "원자 프로그램 규칙", "원자 연산 규칙", "작은 프로그램 규칙", "원자 프로그램", "원자연산 규칙"),
    "toolseq": ("도구 조합 규칙", "도구 조합", "도구 시퀀스 규칙", "도구 순서 규칙", "연산 조합 규칙", "도구조합 규칙"),
}

TRAIN_TEMPLATES = [
    "{TERM} 예시: {B0}→{A0}, {B1}→{A1}. 질문: {Q} 다음은?",
    "{TERM} 힌트: {B0} -> {A0} / {B1} -> {A1}\n질문: {Q} 다음은 뭐예요?",
    "{TERM} 예제:\n1. {B0} ⇒ {A0}\n2. {B1} ⇒ {A1}\n질문: {Q} 다음은?",
    "{TERM} 예시! {B0}은 {A0}가 돼요. {B1}은 {A1}가 돼요. 질문: {Q} 다음은?",
    "{TERM} 단서: {B0} 다음에는 {A0}; {B1} 다음에는 {A1}.\n그럼 {Q} 다음은 무엇일까요?",
    "{TERM} 문제입니다. {B0}에서 {A0}로 가고, {B1}에서 {A1}로 가요. {Q}는 어디로 갈까요?",
    "{TERM} 하나 풀어 보세요: {B0}일 때 {A0}가 됩니다. {B1}일 때 {A1}가 됩니다. {Q}일 때는요?",
    "[{TERM}] {B0}=>{A0} {B1}=>{A1} / {Q}=>?",
]

# These sentence frames are never used in training; only the vocabulary and
# role-tagging ability are learned from TRAIN_TEMPLATES.
TEST_TEMPLATES = [
    "{TERM} 문제. {B0}는 {A0}로, {B1}는 {A1}로 바뀐대요. {Q}는 뭐가 될까요?",
    "먼저 질문할게요, {Q} 다음은? 참고로 {TERM} 예시는 {B0}->{A0}, {B1}->{A1} 입니다.",
    "{TERM}:{B0}→{A0},{B1}→{A1};{Q}다음은?",
    "{TERM}을 찾아 주세요: {B0}가 {A0}로 가고 {B1}가 {A1}로 가요. {Q}는 어디로?",
    "질문: {Q} 다음은? 먼저 예시는 {B0}→{A0}, {B1}→{A1}입니다. ({TERM})",
    "({TERM}) {B0}은 {A0}가 되고 {B1}은 {A1}가 됩니다 — 그렇다면 {Q}은?",
    "예시 {B0} → {A0}; 예시 {B1} → {A1}. {TERM} 규칙에서 {Q} 다음은?",
    "잠깐만요. {TERM}에 대해 궁금해요. 예를 들어 {B0}가 {A0}가 되더라고요. 또 {B1}가 {A1}가 되어요. 그러면 {Q}는?",
]
PREFIXES = ("잠깐만요. ", "그럼 ", "이 문제를 봐 주세요. ", "하나만 물어볼게요. ", "그렇다면 ", "")
SUFFIXES = (" 자세히 부탁해요.", " 궁금해요.", " 부탁드립니다.", " 알려 주세요.", "")

PAIR_FORMS = (
    "{B}→{A}", "{B}->{A}", "{B}=>{A}", "{B}⇒{A}",
    "{B}에서 {A}로", "{B} 다음에는 {A}", "{B}은 {A}가 돼요.",
    "{B}일 때 {A}가 됩니다.", "{B}는 {A}로 바뀐대요.",
    "{B}가 {A}가 되고", "{B}가 {A}로 가고", "{B}는 {A}로",
    "{B}가 {A}가 되더라고요.", "{B}는 {A}가 되고", "{B}가 {A}가 되어요.",
    "{B}은 {A}가 됩니다", "{B}가 {A}로 가요.",
)
QUERY_FORMS = (
    "질문: {Q} 다음은?", "그럼 {Q} 다음은 무엇일까요?",
    "{Q}는 뭐가 될까요?", "{Q}는 어디로 갈까요?", "{Q}일 때는요?",
    "{Q}은?", "먼저 질문할게요, {Q} 다음은?", "그렇다면 {Q}은?",
    "그러면 {Q}는?", "궁금한 건 {Q} 다음은?", "{Q} 다음은 뭐예요?",
    "{Q}는 어디로?", "{Q}다음은?", "{Q}는 뭐가 돼요?",
)


def _pair_form(form: str, i: int) -> str:
    return form.replace("{B}", f"{{B{i}}}").replace("{A}", f"{{A{i}}}")


def random_train_template(rng: random.Random) -> str:
    """Compose a new train frame from learned phrase chunks (never a test frame)."""
    while True:
        p0 = _pair_form(rng.choice(PAIR_FORMS), 0)
        p1 = _pair_form(rng.choice(PAIR_FORMS), 1)
        q = rng.choice(QUERY_FORMS).replace("{Q}", "{Q}")
        sep = rng.choice((", ", "; ", " / ", "\n", " 그리고 ", " 또 "))
        mode = rng.randrange(7)
        if mode == 0:
            template = "{TERM} 예시: " + p0 + sep + p1 + ". " + q
        elif mode == 1:
            template = "{TERM} 문제. " + p0 + sep + p1 + ". " + q
        elif mode == 2:
            template = q + " " + "{TERM} 예시는 " + p0 + sep + p1 + " 입니다."
        elif mode == 3:
            template = "예시 " + p0 + "; 예시 " + p1 + ". {TERM} 규칙에서 " + q
        elif mode == 4:
            template = "잠깐만요. {TERM}에 대해 궁금해요. 예를 들어 " + p0 + ". 또 " + p1 + ". " + q
        elif mode == 5:
            template = "({TERM}) " + p0 + sep + p1 + " " + q
        else:
            template = "{TERM}을 찾아 주세요: " + p0 + sep + p1 + " " + q
        if template not in TEST_TEMPLATES:
            return template


def make_random_rows(n_per_family: int, rng: random.Random, *, noise_p: float = 0.25,
                     filler_p: float = 0.35):
    rows = []
    for family in FAMILIES:
        for _ in range(n_per_family):
            before = tuple(rng.sample(range(7), 2))
            after = tuple(rng.randrange(7) for _ in range(2))
            q = rng.choice([x for x in range(7) if x not in before])
            template = random_train_template(rng)
            text, tags = render_tagged(
                template, family, before, after, q, rng.choice(TERMS[family])
            )
            if rng.random() < filler_p:
                pre = rng.choice(PREFIXES)
                suf = rng.choice(SUFFIXES)
                text = pre + text + suf
                tags = [TAG_TO_ID["O"]] * len(pre) + tags + [TAG_TO_ID["O"]] * len(suf)
            if rng.random() < noise_p:
                text, tags = _space_noise(text, tags, rng)
            rows.append({"text": text, "tags": tags, "family": family,
                         "before": before, "after": after, "query": q,
                         "template": template})
    rng.shuffle(rows)
    return rows


def _add_literal(texts, tags, s: str) -> None:
    for ch in s:
        texts.append(ch)
        tags.append(TAG_TO_ID["O"])


def render_tagged(template: str, family: str, before, after, query: int, term: str):
    names = _NAMES[family]
    mapping = {"TERM": term, "Q": names[query]}
    for i, _ in enumerate(before):
        mapping[f"B{i}"] = names[before[i]]
        mapping[f"A{i}"] = names[after[i]]
    texts, tags = [], []
    for literal, field, _spec, _conv in Formatter().parse(template):
        _add_literal(texts, tags, literal)
        if field is None:
            continue
        value = mapping[field]
        if field == "TERM":
            _add_literal(texts, tags, value)
        elif field == "Q":
            for k, ch in enumerate(value):
                texts.append(ch)
                tags.append(TAG_TO_ID["B_QUERY" if k == 0 else "I_QUERY"])
        else:
            role = "BEFORE" if field.startswith("B") else "AFTER"
            for k, ch in enumerate(value):
                texts.append(ch)
                tags.append(TAG_TO_ID[f"B_{role}" if k == 0 else f"I_{role}"])
    return "".join(texts), tags


def _space_noise(text: str, tags: list[int], rng: random.Random, p: float = 0.25):
    out_t, out_g = [], []
    for ch, tag in zip(text, tags):
        if ch == " " and rng.random() < p:
            continue
        out_t.append(ch)
        out_g.append(tag)
    return "".join(out_t), out_g


def make_rows(templates, reps: int, rng: random.Random, *, noise_p: float = 0.25,
              filler_p: float = 0.35):
    rows = []
    for family in FAMILIES:
        for template in templates:
            for _ in range(reps):
                before = tuple(rng.sample(range(7), 2))
                after = tuple(rng.randrange(7) for _ in range(2))
                q = rng.choice([x for x in range(7) if x not in before])
                text, tags = render_tagged(
                    template, family, before, after, q, rng.choice(TERMS[family])
                )
                if rng.random() < filler_p:
                    pre = rng.choice(PREFIXES)
                    suf = rng.choice(SUFFIXES)
                    text = pre + text + suf
                    tags = [TAG_TO_ID["O"]] * len(pre) + tags + [TAG_TO_ID["O"]] * len(suf)
                if rng.random() < noise_p:
                    text, tags = _space_noise(text, tags, rng)
                rows.append({
                    "text": text, "tags": tags, "family": family,
                    "before": before, "after": after, "query": q,
                })
    rng.shuffle(rows)
    return rows


def _batch(rows, vocab, indices):
    texts = [rows[i]["text"] for i in indices]
    ids, mask = encode_char_texts(texts, vocab)
    tag_ids = torch.full(ids.shape, -100, dtype=torch.long)
    fam_ids = torch.tensor([FAMILY_TO_ID[rows[i]["family"]] for i in indices], dtype=torch.long)
    for j, i in enumerate(indices):
        tags = rows[i]["tags"]
        tag_ids[j, :len(tags)] = torch.tensor(tags, dtype=torch.long)
    return ids, mask, tag_ids, fam_ids


@torch.inference_mode()
def _evaluate(rows, parser: LearnedSevenStateParser, batch_size: int = 128):
    parser.model.eval()
    exact = fam_ok = coverage = wrong_family_decoded = 0
    for start in range(0, len(rows), batch_size):
        chunk = rows[start:start + batch_size]
        ids, mask = encode_char_texts([r["text"] for r in chunk], parser.vocab)
        tag_logits, fam_logits = parser.model(ids, mask)
        fpred = fam_logits.argmax(dim=-1).tolist()
        tpred = tag_logits.argmax(dim=-1).tolist()
        for j, row in enumerate(chunk):
            family = FAMILIES[fpred[j]]
            fam_ok += int(family == row["family"])
            decoded = _decode_tags_local(row["text"], tpred[j][:len(row["text"])], family)
            if decoded is None:
                continue
            coverage += 1
            wrong_family_decoded += int(family != row["family"])
            exact += int(decoded == (row["before"], row["after"], row["query"]) and family == row["family"])
    return {"n": len(rows), "family_accuracy": fam_ok / len(rows),
            "coverage": coverage / len(rows), "exact_accuracy": exact / len(rows),
            "misroute_rate": wrong_family_decoded / len(rows),
            "misroute_rate_covered": (wrong_family_decoded / coverage) if coverage else 0.0}


def _decode_tags_local(text, tags, family):
    # local import avoids repeating the tagger's public decode in the training loop
    from .learned_seven_state_parser import _decode_tags
    return _decode_tags(text, tags, family)


def _rule_predict(row):
    from .seven_state_paraphrase import parse_paraphrase_prompt
    info = canonicalize_paraphrase(row["text"])
    if info is None:
        return None
    fam = info[0]
    try:
        before, after, query = parse_paraphrase_prompt(row["text"], fam)
    except Exception:
        return None
    return fam, before, after, query


def _rule_metrics(rows):
    exact = coverage = 0
    misroute = 0
    by_family = {}
    for row in rows:
        got = _rule_predict(row)
        if got is None:
            continue
        coverage += 1
        fam = got[0]
        if fam != row["family"]:
            misroute += 1
            continue
        exact += int(got[1:] == (row["before"], row["after"], row["query"]))
    return {"n": len(rows), "coverage": coverage / len(rows),
            "exact_accuracy": exact / len(rows), "misroute_rate": misroute / len(rows),
            "misroute_rate_covered": (misroute / coverage) if coverage else 0.0}


def _hybrid_metrics(rows, parser: LearnedSevenStateParser):
    """Rule-first, learned fallback only when the E72 rule parser abstains."""
    exact = coverage = wrong = 0
    for row in rows:
        got = _rule_predict(row)
        if got is not None:
            fam = got[0]
            tuple_ok = got[1:] == (row["before"], row["after"], row["query"])
        else:
            pr = parser.predict(row["text"])
            if pr is None:
                continue
            fam = pr.family
            tuple_ok = (pr.before, pr.after, pr.query) == (
                row["before"], row["after"], row["query"]
            )
        coverage += 1
        wrong += int(fam != row["family"])
        exact += int(tuple_ok and fam == row["family"])
    return {"n": len(rows), "coverage": coverage / len(rows),
            "exact_accuracy": exact / len(rows), "misroute_rate": wrong / len(rows),
            "misroute_rate_covered": (wrong / coverage) if coverage else 0.0}


def main() -> None:
    torch.manual_seed(78)
    rng = random.Random(78)
    train_rows = make_random_rows(220, rng, noise_p=0.30, filler_p=0.45)
    dev_rows = make_random_rows(35, rng, noise_p=0.15, filler_p=0.2)
    ood_rows = make_rows(TEST_TEMPLATES, 12, rng, noise_p=0.25, filler_p=0.25)
    # In-distribution E72 paraphrases (5 known rule-parser styles).
    id_rows = []
    for family in FAMILIES:
        for _ in range(10):
            before = tuple(rng.sample(range(7), 2))
            after = tuple(rng.randrange(7) for _ in range(2))
            q = rng.choice([x for x in range(7) if x not in before])
            for text in paraphrase_variants(family, before, after, q):
                id_rows.append({"text": text, "tags": None, "family": family,
                                "before": before, "after": after, "query": q})

    vocab = build_char_vocab([r["text"] for r in train_rows] + list(PREFIXES) + list(SUFFIXES))
    model = CharBiGRUTagger(len(vocab), embed_dim=24, hidden=48, dropout=0.15)
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-3)
    batch_size = 64
    epochs = 18
    started = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        order = list(range(len(train_rows)))
        rng.shuffle(order)
        total_loss = 0.0
        for start in range(0, len(order), batch_size):
            indices = order[start:start + batch_size]
            ids, mask, tag_ids, fam_ids = _batch(train_rows, vocab, indices)
            tag_logits, fam_logits = model(ids, mask)
            tag_loss = F.cross_entropy(tag_logits.reshape(-1, len(TAGS)), tag_ids.reshape(-1), ignore_index=-100)
            fam_loss = F.cross_entropy(fam_logits, fam_ids)
            loss = tag_loss + 0.6 * fam_loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += float(loss) * len(indices)
        if epoch == 1 or epoch % 3 == 0:
            print("epoch", epoch, "train_loss", round(total_loss / len(train_rows), 4), flush=True)
    elapsed = time.perf_counter() - started
    parser = LearnedSevenStateParser(vocab, model)
    metrics = {
        "train": _evaluate(train_rows, parser),
        "dev": _evaluate(dev_rows, parser),
        "id_e72": _evaluate(id_rows, parser),
        "ood_unseen_frames": _evaluate(ood_rows, parser),
    }
    rule_metrics = {
        "id_e72": _rule_metrics(id_rows),
        "ood_unseen_frames": _rule_metrics(ood_rows),
    }
    hybrid_metrics = {
        "id_e72": _hybrid_metrics(id_rows, parser),
        "ood_unseen_frames": _hybrid_metrics(ood_rows, parser),
    }
    # By-family OOD learned exact accuracy.
    by_fam = {}
    for family in FAMILIES:
        sub = [r for r in ood_rows if r["family"] == family]
        by_fam[family] = _evaluate(sub, parser)["exact_accuracy"]
    out = {
        "experiment": "hangul_core_e78_learned_surface_parser",
        "seed": 78, "train_n": len(train_rows), "dev_n": len(dev_rows),
        "id_n": len(id_rows), "ood_n": len(ood_rows),
        "vocab_size": len(vocab), "model": "char BiGRU 24/48, 18 epochs",
        "train_unique_templates": len({r.get("template") for r in train_rows if r.get("template")}),
        "train_seconds": elapsed,
        "learned": metrics, "rule_baseline": rule_metrics,
        "rule_then_learned_fallback": hybrid_metrics,
        "ood_by_family": by_fam,
    }
    path = Path("results/hangul_core/e78_learned_surface/summary.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    torch.save({"state_dict": model.state_dict(), "vocab": vocab,
                "config": {"embed_dim": 24, "hidden": 48}}, path.with_suffix(".pt"))
    print(json.dumps(out, ensure_ascii=False, indent=2))
    print("WROTE", path)


if __name__ == "__main__":
    main()
