"""Korean tokenization strategies for the Phase-2 synthetic pilot.

Three tokenizers are built from the *same* tokenizer-training corpus (never
from evaluation/OOD text):

* :class:`SyllableTokenizer` -- one Unicode code point (usually a Hangul
  syllable) is one token.
* :class:`JamoTokenizer` -- NFD jamo decomposition.  By default the eleven
  two-consonant final clusters (겹받침) are additionally split into their two
  simple jamo; ``split_compound_finals=False`` keeps the raw NFD sequence.
* :class:`BPETokenizer` -- a small ByteLevel (or character-level) BPE trained
  with the ``tokenizers`` library.

The module also provides JSON-serialisable measurements used by the pilot:
token counts, word/morpheme boundary alignment, unk/unseen-token rates, and
round-trip rates on both normal and OOV-stress text.

Nothing here depends on a neural model.  In particular no GPU is touched.
"""
from __future__ import annotations

import math
import statistics
import unicodedata
from collections import Counter
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

from tokenizers import Regex, Tokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.decoders import Fuse as FuseDecoder
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel, Split
from tokenizers.pre_tokenizers import Sequence as PreTokenizerSequence
from tokenizers.trainers import BpeTrainer

# All three strategies share the same four special tokens and IDs.  This lets
# the task module and the collator stay tokenizer-agnostic.
SPECIAL_TOKENS: tuple[str, ...] = ("<pad>", "<unk>", "<bos>", "<eos>")
PAD_TOKEN_ID = 0
UNK_TOKEN_ID = 1
BOS_TOKEN_ID = 2
EOS_TOKEN_ID = 3
SPECIAL_TOKEN_IDS: frozenset[int] = frozenset(range(len(SPECIAL_TOKENS)))
REPLACEMENT_CHAR = "\ufffd"

# The eleven Korean compound final consonants (겹받침), decomposed into two
# trailing jamo.  SSANGKIYEOK (ᆩ) and SSANGSIOS (ᆻ) are double but simple
# finals, not two-consonant clusters, and are deliberately not in this table.
_COMPOUND_FINAL_EXPANSION: dict[str, tuple[str, str]] = {
    "\u11aa": ("\u11a8", "\u11ba"),  # ㄳ  -> ㄱ + ㅅ
    "\u11ac": ("\u11ab", "\u11bd"),  # ㄵ  -> ㄴ + ㅈ
    "\u11ad": ("\u11ab", "\u11c2"),  # ㄶ  -> ㄴ + ㅎ
    "\u11b0": ("\u11af", "\u11a8"),  # ㄺ  -> ㄹ + ㄱ
    "\u11b1": ("\u11af", "\u11b7"),  # ㄻ  -> ㄹ + ㅁ
    "\u11b2": ("\u11af", "\u11b8"),  # ㄼ  -> ㄹ + ㅂ
    "\u11b3": ("\u11af", "\u11ba"),  # ㄽ  -> ㄹ + ㅅ
    "\u11b4": ("\u11af", "\u11c0"),  # ㄾ  -> ㄹ + ㅌ
    "\u11b5": ("\u11af", "\u11c1"),  # ㄿ  -> ㄹ + ㅍ
    "\u11b6": ("\u11af", "\u11c2"),  # ㅀ  -> ㄹ + ㅎ
    "\u11b9": ("\u11b8", "\u11ba"),  # ㅄ  -> ㅂ + ㅅ
}
_COMPOUND_FINAL_COMPOSITION: dict[str, str] = {
    first + second: cluster
    for cluster, (first, second) in _COMPOUND_FINAL_EXPANSION.items()
}


def decompose_jamo(text: str, *, split_compound_finals: bool = True) -> str:
    """Return the canonical (NFD) jamo sequence for ``text``.

    NFD already turns a precomposed syllable into leading consonant + vowel
    (+ trailing consonant) and keeps a compound final as one trailing-jamo
    code point.  With ``split_compound_finals=True`` that trailing jamo is
    expanded with the standard table above (e.g. 닭 -> ㄷ, ㅏ, ㄹ, ㄱ).
    Compatibility jamo (e.g. U+3131 ㄱ) are left untouched by NFD.
    """

    nfd = unicodedata.normalize("NFD", text)
    if not split_compound_finals:
        return nfd
    out: list[str] = []
    for char in nfd:
        expansion = _COMPOUND_FINAL_EXPANSION.get(char)
        if expansion is None:
            out.append(char)
        else:
            out.extend(expansion)
    return "".join(out)


def compose_jamo(jamo_text: str, *, split_compound_finals: bool = True) -> str:
    """Inverse of :func:`decompose_jamo` (canonical NFC recomposition)."""

    if split_compound_finals:
        chars = list(jamo_text)
        merged: list[str] = []
        index = 0
        while index < len(chars):
            if index + 1 < len(chars):
                cluster = _COMPOUND_FINAL_COMPOSITION.get(
                    chars[index] + chars[index + 1]
                )
            else:
                cluster = None
            if cluster is not None:
                merged.append(cluster)
                index += 2
            else:
                merged.append(chars[index])
                index += 1
        jamo_text = "".join(merged)
    return unicodedata.normalize("NFC", jamo_text)


def _as_text_list(texts: Iterable[str]) -> list[str]:
    if isinstance(texts, str):
        raise TypeError("texts must be an iterable of strings, not one string")
    out = list(texts)
    if any(not isinstance(text, str) for text in out):
        raise TypeError("every text must be a str")
    if not out or not any(out):
        raise ValueError("texts must contain at least one non-empty string")
    return out


@dataclass(frozen=True)
class TokenizedText:
    """Token IDs, display pieces and character offsets in the input text.

    ``offsets`` are ``(start, end)`` character offsets.  For the syllable and
    jamo tokenizers they are exact per-character spans.  For ByteLevel BPE
    they are the offsets reported by ``tokenizers``: tokens may cover partial
    UTF-8 bytes, so spans can overlap and must only be used as an approximate
    mapping to the original text.  Use :func:`predicted_char_boundaries` for
    the alignment measurements instead of slicing with these offsets.
    """

    ids: tuple[int, ...]
    pieces: tuple[str, ...]
    offsets: tuple[tuple[int, int], ...]

    def __post_init__(self) -> None:
        if not (len(self.ids) == len(self.pieces) == len(self.offsets)):
            raise ValueError("ids, pieces and offsets must have the same length")

    def __len__(self) -> int:
        return len(self.ids)


class KoreanTokenizerBase:
    """Common read-only interface of the three Korean tokenizer strategies."""

    kind: str = "base"
    description: str = ""
    name: str = "tokenizer"
    # True when every token offset is an exact contiguous character span
    # covering whole input characters (syllable/jamo/char-level BPE).  The
    # boundary measurement can then avoid repeated prefix decoding.
    exact_char_offsets: bool = False

    # ------------------------------------------------------------------
    # Required tokenizer methods
    # ------------------------------------------------------------------
    def encode_with_offsets(self, text: str) -> TokenizedText:
        raise NotImplementedError

    def encode(self, text: str) -> list[int]:
        """Encode plain text to token IDs (never adds BOS/EOS/PAD)."""

        return list(self.encode_with_offsets(text).ids)

    def decode(
        self, ids: Iterable[int], *, skip_special_tokens: bool = True
    ) -> str:
        """Decode token IDs.

        With ``skip_special_tokens=True`` PAD/BOS/EOS are omitted and an UNK
        token becomes U+FFFD in the vocabulary-based tokenizers, so data loss
        stays visible.  ByteLevel BPE can decode arbitrary bytes without UNK.
        """

        raise NotImplementedError

    # ------------------------------------------------------------------
    # Vocabulary views
    # ------------------------------------------------------------------
    @property
    def vocab_size(self) -> int:
        raise NotImplementedError

    @property
    def vocab(self) -> dict[str, int]:
        """A fresh ``piece -> id`` mapping (special tokens included)."""

        raise NotImplementedError

    def id_to_piece(self, token_id: int) -> str:
        raise NotImplementedError

    @property
    def seen_ids(self) -> frozenset[int]:
        """IDs observed when encoding the tokenizer-training corpus."""

        raise NotImplementedError

    @property
    def pad_token_id(self) -> int:
        return PAD_TOKEN_ID

    @property
    def unk_token_id(self) -> int:
        return UNK_TOKEN_ID

    @property
    def bos_token_id(self) -> int:
        return BOS_TOKEN_ID

    @property
    def eos_token_id(self) -> int:
        return EOS_TOKEN_ID

    def vocab_info(self) -> dict[str, Any]:
        """JSON-serialisable summary of vocabulary statistics."""

        return {
            "name": self.name,
            "kind": self.kind,
            "description": self.description,
            "vocab_size": int(self.vocab_size),
            "n_special_tokens": len(SPECIAL_TOKENS),
            "special_tokens": {
                token: index for index, token in enumerate(SPECIAL_TOKENS)
            },
            "n_content_tokens": int(self.vocab_size - len(SPECIAL_TOKENS)),
            "n_seen_ids": len(self.seen_ids),
        }

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(name={self.name!r}, "
            f"vocab_size={self.vocab_size})"
        )


# ---------------------------------------------------------------------------
# (a) One code point (usually one Hangul syllable) = one token
# ---------------------------------------------------------------------------
class SyllableTokenizer(KoreanTokenizerBase):
    """One Unicode code point is one token.

    The vocabulary is learned from characters seen in the tokenizer-training
    corpus.  Whitespace, digits and punctuation are ordinary single-code-point
    tokens.  Anything absent from the vocabulary becomes ``<unk>``.
    """

    kind = "syllable"
    exact_char_offsets = True
    description = "Unicode 문자(보통 한글 음절) 1개 = 토큰 1개; 공백/문장부호도 문자 토큰"

    def __init__(
        self,
        symbols: Iterable[str],
        *,
        name: str = "syllable",
        seen_ids: Iterable[int] | None = None,
    ) -> None:
        content = sorted(set(symbols))
        for symbol in content:
            if not isinstance(symbol, str) or len(symbol) != 1:
                raise ValueError(
                    f"syllable vocabulary entries must be one code point: {symbol!r}"
                )
        if any(token in content for token in SPECIAL_TOKENS):
            raise ValueError("special tokens cannot be syllable symbols")
        self.name = name
        self._content = tuple(content)
        self._pieces = SPECIAL_TOKENS + self._content
        self._stoi = {piece: index for index, piece in enumerate(self._pieces)}
        if len(self._stoi) != len(self._pieces):
            raise ValueError("duplicate vocabulary entries")
        if seen_ids is None:
            seen_ids = range(len(SPECIAL_TOKENS), len(self._pieces))
        self._seen_ids = frozenset(int(i) for i in seen_ids)

    @classmethod
    def from_texts(
        cls,
        texts: Iterable[str],
        *,
        min_frequency: int = 1,
        max_vocab_size: int | None = None,
        name: str = "syllable",
    ) -> "SyllableTokenizer":
        texts = _as_text_list(texts)
        counts = Counter(char for text in texts for char in text)
        items = [(char, count) for char, count in counts.items() if count >= min_frequency]
        items.sort(key=lambda item: (-item[1], item[0]))
        if max_vocab_size is not None:
            items = items[: max(0, int(max_vocab_size))]
        tokenizer = cls((char for char, _ in items), name=name)
        tokenizer._seen_ids = frozenset(
            token_id
            for text in texts
            for token_id in tokenizer.encode(text)
        )
        return tokenizer

    @property
    def vocab_size(self) -> int:
        return len(self._pieces)

    @property
    def vocab(self) -> dict[str, int]:
        return dict(self._stoi)

    @property
    def seen_ids(self) -> frozenset[int]:
        return self._seen_ids

    def id_to_piece(self, token_id: int) -> str:
        token_id = int(token_id)
        if not (0 <= token_id < len(self._pieces)):
            raise ValueError(f"token id out of range: {token_id}")
        return self._pieces[token_id]

    def vocab_info(self) -> dict[str, Any]:
        info = super().vocab_info()
        info["n_character_tokens"] = len(self._content)
        return info

    def encode_with_offsets(self, text: str) -> TokenizedText:
        ids: list[int] = []
        pieces: list[str] = []
        offsets: list[tuple[int, int]] = []
        for index, char in enumerate(text):
            token_id = self._stoi.get(char, UNK_TOKEN_ID)
            ids.append(token_id)
            pieces.append(self._pieces[token_id])
            offsets.append((index, index + 1))
        return TokenizedText(tuple(ids), tuple(pieces), tuple(offsets))

    def decode(
        self, ids: Iterable[int], *, skip_special_tokens: bool = True
    ) -> str:
        out: list[str] = []
        for raw_id in ids:
            token_id = int(raw_id)
            if token_id == UNK_TOKEN_ID:
                out.append(REPLACEMENT_CHAR if skip_special_tokens else "<unk>")
            elif token_id in (PAD_TOKEN_ID, BOS_TOKEN_ID, EOS_TOKEN_ID):
                if not skip_special_tokens:
                    out.append(SPECIAL_TOKENS[token_id])
            elif 0 <= token_id < len(self._pieces):
                out.append(self._pieces[token_id])
            else:
                raise ValueError(f"token id out of range: {token_id}")
        return "".join(out)


# ---------------------------------------------------------------------------
# (b) Jamo decomposition (NFD), optional compound-final splitting
# ---------------------------------------------------------------------------
class JamoTokenizer(KoreanTokenizerBase):
    """NFD jamo sequence with correct compound-final handling.

    With ``split_compound_finals=True`` (the default) a syllable such as 닭 is
    four jamo tokens (ᄃ, ᅡ, ᆯ, ᆨ), because the cluster final ᆰ is expanded to
    its two components.  With ``False`` the raw NFD sequence is used: three
    tokens (ᄃ, ᅡ, ᆰ).  Decoding recombines clusters and applies NFC.  The
    canonical round-trip domain is NFC-normalised text, so an input already
    written as decomposed conjoining jamo coming back as precomposed Hangul is
    expected Unicode normalisation, not a bug.
    """

    kind = "jamo"
    exact_char_offsets = True
    description = "NFD 자모 시퀀스; 기본 설정은 겹받침 11종을 두 자모로 추가 분해, NFC로 재합성"

    def __init__(
        self,
        symbols: Iterable[str],
        *,
        split_compound_finals: bool = True,
        name: str | None = None,
        seen_ids: Iterable[int] | None = None,
    ) -> None:
        content = sorted(set(symbols))
        for symbol in content:
            if not isinstance(symbol, str) or len(symbol) != 1:
                raise ValueError(
                    f"jamo vocabulary entries must be one code point: {symbol!r}"
                )
        self.name = name or ("jamo" if split_compound_finals else "jamo-nfd")
        self.split_compound_finals = bool(split_compound_finals)
        self._content = tuple(content)
        self._pieces = SPECIAL_TOKENS + self._content
        self._stoi = {piece: index for index, piece in enumerate(self._pieces)}
        if len(self._stoi) != len(self._pieces):
            raise ValueError("duplicate vocabulary entries")
        if seen_ids is None:
            seen_ids = range(len(SPECIAL_TOKENS), len(self._pieces))
        self._seen_ids = frozenset(int(i) for i in seen_ids)

    @classmethod
    def from_texts(
        cls,
        texts: Iterable[str],
        *,
        split_compound_finals: bool = True,
        min_frequency: int = 1,
        max_vocab_size: int | None = None,
        name: str | None = None,
    ) -> "JamoTokenizer":
        texts = _as_text_list(texts)
        counts = Counter(
            char
            for text in texts
            for char in decompose_jamo(
                text, split_compound_finals=split_compound_finals
            )
        )
        items = [(char, count) for char, count in counts.items() if count >= min_frequency]
        items.sort(key=lambda item: (-item[1], item[0]))
        if max_vocab_size is not None:
            items = items[: max(0, int(max_vocab_size))]
        tokenizer = cls(
            (char for char, _ in items),
            split_compound_finals=split_compound_finals,
            name=name,
        )
        tokenizer._seen_ids = frozenset(
            token_id
            for text in texts
            for token_id in tokenizer.encode(text)
        )
        return tokenizer

    @property
    def vocab_size(self) -> int:
        return len(self._pieces)

    @property
    def vocab(self) -> dict[str, int]:
        return dict(self._stoi)

    @property
    def seen_ids(self) -> frozenset[int]:
        return self._seen_ids

    def id_to_piece(self, token_id: int) -> str:
        token_id = int(token_id)
        if not (0 <= token_id < len(self._pieces)):
            raise ValueError(f"token id out of range: {token_id}")
        return self._pieces[token_id]

    def vocab_info(self) -> dict[str, Any]:
        info = super().vocab_info()
        info["split_compound_finals"] = self.split_compound_finals
        info["n_jamo_tokens"] = sum(
            1 for piece in self._content if "\u1100" <= piece <= "\u11ff"
        )
        info["n_other_tokens"] = len(self._content) - info["n_jamo_tokens"]
        return info

    def encode_with_offsets(self, text: str) -> TokenizedText:
        ids: list[int] = []
        pieces: list[str] = []
        offsets: list[tuple[int, int]] = []
        for index, char in enumerate(text):
            decomposed = decompose_jamo(
                char, split_compound_finals=self.split_compound_finals
            )
            for jamo in decomposed:
                token_id = self._stoi.get(jamo, UNK_TOKEN_ID)
                ids.append(token_id)
                pieces.append(self._pieces[token_id])
                offsets.append((index, index + 1))
        return TokenizedText(tuple(ids), tuple(pieces), tuple(offsets))

    def decode(
        self, ids: Iterable[int], *, skip_special_tokens: bool = True
    ) -> str:
        pieces: list[str] = []
        for raw_id in ids:
            token_id = int(raw_id)
            if token_id == UNK_TOKEN_ID:
                pieces.append(REPLACEMENT_CHAR if skip_special_tokens else "<unk>")
            elif token_id in (PAD_TOKEN_ID, BOS_TOKEN_ID, EOS_TOKEN_ID):
                if not skip_special_tokens:
                    pieces.append(SPECIAL_TOKENS[token_id])
            elif 0 <= token_id < len(self._pieces):
                pieces.append(self._pieces[token_id])
            else:
                raise ValueError(f"token id out of range: {token_id}")
        return compose_jamo(
            "".join(pieces), split_compound_finals=self.split_compound_finals
        )


# ---------------------------------------------------------------------------
# (c) Lightly trained BPE from the tokenizers library
# ---------------------------------------------------------------------------
class BPETokenizer(KoreanTokenizerBase):
    """ByteLevel BPE (default) or character-level BPE.

    ByteLevel BPE starts from all 256 byte symbols, so *any* Unicode text can
    be encoded without ``<unk>`` and decoded exactly.  By default whitespace
    chunks are isolated from the neighbouring word, which keeps token
    boundaries interpretable around Korean word boundaries.  Set
    ``byte_level=False`` for a character-level BPE; that variant can emit
    ``<unk>`` for characters absent from its training corpus.
    """

    kind = "bpe"
    description = "tokenizers ByteLevel BPE; 공백은 별도 청크로 분리, 말뭉치에서 경량 학습"

    def __init__(
        self,
        backend: Tokenizer,
        *,
        name: str,
        byte_level: bool,
        isolate_whitespace: bool,
        seen_ids: Iterable[int],
        requested_vocab_size: int | None = None,
        min_frequency: int | None = None,
        n_training_texts: int | None = None,
    ) -> None:
        self.name = name
        self._backend = backend
        self.byte_level = bool(byte_level)
        self.isolate_whitespace = bool(isolate_whitespace) and self.byte_level
        self.exact_char_offsets = not self.byte_level
        self._seen_ids = frozenset(int(i) for i in seen_ids)
        self.requested_vocab_size = requested_vocab_size
        self.min_frequency = min_frequency
        self.n_training_texts = n_training_texts
        description = (
            "tokenizers ByteLevel BPE"
            if self.byte_level
            else "tokenizers 문자(character) 단위 BPE"
        )
        if self.byte_level and self.isolate_whitespace:
            description += "; 공백 바이트를 별도 토큰 청크로 분리"
        if not self.byte_level:
            description += "; 학습 말뭉치 밖 문자는 <unk>"
        self.description = description

    @classmethod
    def from_texts(
        cls,
        texts: Iterable[str],
        *,
        vocab_size: int = 800,
        min_frequency: int = 2,
        byte_level: bool = True,
        isolate_whitespace: bool = True,
        name: str | None = None,
    ) -> "BPETokenizer":
        texts = _as_text_list(texts)
        vocab_size = int(vocab_size)
        min_frequency = int(min_frequency)
        if vocab_size <= len(SPECIAL_TOKENS):
            raise ValueError("vocab_size is too small for the four special tokens")
        if min_frequency < 1:
            raise ValueError("min_frequency must be >= 1")

        backend = Tokenizer(BPE(unk_token="<unk>"))
        backend.add_special_tokens(list(SPECIAL_TOKENS))
        if byte_level:
            if isolate_whitespace:
                # First apply the GPT-2-style split into word/punctuation
                # chunks, then pull the space marker off as its own chunk.
                backend.pre_tokenizer = PreTokenizerSequence(
                    [
                        ByteLevel(add_prefix_space=False, use_regex=True),
                        Split(Regex("\u0120"), behavior="isolated"),
                    ]
                )
            else:
                backend.pre_tokenizer = ByteLevel(
                    add_prefix_space=False, use_regex=True
                )
            backend.decoder = ByteLevelDecoder()
            initial_alphabet = ByteLevel.alphabet()
        else:
            backend.decoder = FuseDecoder()
            initial_alphabet = sorted(set("".join(texts)))

        minimum = len(initial_alphabet) + len(SPECIAL_TOKENS)
        if vocab_size < minimum:
            if byte_level:
                raise ValueError(
                    "ByteLevel BPE needs vocab_size >= 260 "
                    "(256 byte symbols + 4 special tokens)"
                )
            raise ValueError(
                f"character-level BPE needs vocab_size >= {minimum} for this corpus"
            )

        trainer = BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=min_frequency,
            special_tokens=list(SPECIAL_TOKENS),
            initial_alphabet=initial_alphabet,
            show_progress=False,
        )
        backend.train_from_iterator(texts, trainer=trainer, length=len(texts))
        actual_vocab_size = int(backend.get_vocab_size(with_added_tokens=True))
        seen = frozenset(
            int(token_id)
            for text in texts
            for token_id in backend.encode(text, add_special_tokens=False).ids
        )
        auto_name = (
            f"bpe-byte-{actual_vocab_size}"
            if byte_level
            else f"bpe-char-{actual_vocab_size}"
        )
        return cls(
            backend,
            name=name or auto_name,
            byte_level=byte_level,
            isolate_whitespace=isolate_whitespace,
            seen_ids=seen,
            requested_vocab_size=vocab_size,
            min_frequency=min_frequency,
            n_training_texts=len(texts),
        )

    @property
    def backend(self) -> Tokenizer:
        """The underlying ``tokenizers.Tokenizer`` (for inspection only)."""

        return self._backend

    @property
    def vocab_size(self) -> int:
        return int(self._backend.get_vocab_size(with_added_tokens=True))

    @property
    def vocab(self) -> dict[str, int]:
        return dict(self._backend.get_vocab(with_added_tokens=True))

    @property
    def seen_ids(self) -> frozenset[int]:
        return self._seen_ids

    def id_to_piece(self, token_id: int) -> str:
        token_id = int(token_id)
        if not (0 <= token_id < self.vocab_size):
            raise ValueError(f"token id out of range: {token_id}")
        piece = self._backend.id_to_token(token_id)
        if piece is None:
            raise ValueError(f"no piece for token id: {token_id}")
        return piece

    def vocab_info(self) -> dict[str, Any]:
        info = super().vocab_info()
        info.update(
            {
                "byte_level": self.byte_level,
                "isolate_whitespace": self.isolate_whitespace,
                "requested_vocab_size": self.requested_vocab_size,
                "min_frequency": self.min_frequency,
                "n_training_texts": self.n_training_texts,
            }
        )
        return info

    def encode_with_offsets(self, text: str) -> TokenizedText:
        encoding = self._backend.encode(text, add_special_tokens=False)
        return TokenizedText(
            tuple(int(i) for i in encoding.ids),
            tuple(encoding.tokens),
            tuple((int(start), int(end)) for start, end in encoding.offsets),
        )

    def decode(
        self, ids: Iterable[int], *, skip_special_tokens: bool = True
    ) -> str:
        ids_list = [int(i) for i in ids]
        if self.byte_level:
            return self._backend.decode(
                ids_list, skip_special_tokens=skip_special_tokens
            )
        # Character-level BPE: make UNK loss visible, as for the other
        # vocabulary-based tokenizers, instead of silently dropping it.
        out: list[str] = []
        for token_id in ids_list:
            if token_id == UNK_TOKEN_ID:
                out.append(REPLACEMENT_CHAR if skip_special_tokens else "<unk>")
            elif token_id in (PAD_TOKEN_ID, BOS_TOKEN_ID, EOS_TOKEN_ID):
                if not skip_special_tokens:
                    out.append(SPECIAL_TOKENS[token_id])
            elif 0 <= token_id < self.vocab_size:
                out.append(self.id_to_piece(token_id))
            else:
                raise ValueError(f"token id out of range: {token_id}")
        return "".join(out)


# ---------------------------------------------------------------------------
# Convenience builder: all default strategies built from the same corpus
# ---------------------------------------------------------------------------
def build_pilot_tokenizers(
    train_texts: Iterable[str],
    *,
    bpe_vocab_size: int = 800,
    bpe_min_frequency: int = 2,
    bpe_byte_level: bool = True,
    bpe_isolate_whitespace: bool = True,
    jamo_split_compound_finals: bool = True,
    include_bpe_char: bool = False,
) -> dict[str, KoreanTokenizerBase]:
    """Fit the three tokenizer strategies on ``train_texts`` only.

    Returns an ordered dict with keys ``"syllable"``, ``"jamo"`` and ``"bpe"``.
    Pass training-split texts only: tokenizer fitting is part of the pipeline
    and must not see OOD text.  With ``include_bpe_char=True`` an additional
    ``"bpe_char"`` (character-level BPE) entry is added for a side comparison.
    """

    texts = _as_text_list(train_texts)
    tokenizers: dict[str, KoreanTokenizerBase] = {
        "syllable": SyllableTokenizer.from_texts(texts, name="syllable"),
        "jamo": JamoTokenizer.from_texts(
            texts,
            split_compound_finals=jamo_split_compound_finals,
            name="jamo",
        ),
        "bpe": BPETokenizer.from_texts(
            texts,
            vocab_size=bpe_vocab_size,
            min_frequency=bpe_min_frequency,
            byte_level=bpe_byte_level,
            isolate_whitespace=bpe_isolate_whitespace,
            name="bpe-byte" if bpe_byte_level else "bpe-char",
        ),
    }
    if include_bpe_char:
        tokenizers["bpe_char"] = BPETokenizer.from_texts(
            texts,
            vocab_size=bpe_vocab_size,
            min_frequency=bpe_min_frequency,
            byte_level=False,
            name="bpe-char",
        )
    return tokenizers


# ---------------------------------------------------------------------------
# Measurements: token counts, boundaries, unk/unseen risk, OOV stress
# ---------------------------------------------------------------------------
def token_length_stats(
    tokenizer: KoreanTokenizerBase, texts: Iterable[str]
) -> dict[str, Any]:
    """Summarise per-example token counts for ``texts``."""

    lengths = [len(tokenizer.encode(text)) for text in texts]
    if not lengths:
        return {
            "n_examples": 0,
            "tokens_total": 0,
            "tokens_mean": 0.0,
            "tokens_median": 0.0,
            "tokens_min": 0,
            "tokens_max": 0,
            "tokens_p95": 0,
        }
    ordered = sorted(lengths)
    p95_index = max(0, math.ceil(0.95 * len(ordered)) - 1)
    return {
        "n_examples": len(lengths),
        "tokens_total": int(sum(lengths)),
        "tokens_mean": float(sum(lengths) / len(lengths)),
        "tokens_median": float(statistics.median(ordered)),
        "tokens_min": int(ordered[0]),
        "tokens_max": int(ordered[-1]),
        "tokens_p95": int(ordered[p95_index]),
    }


def predicted_char_boundaries(
    tokenizer: KoreanTokenizerBase, text: str
) -> set[int]:
    """Character positions where a token prefix decodes to a valid text prefix.

    A token boundary is counted only when cutting the token stream there
    yields a complete prefix of the original NFC text.  ByteLevel BPE can
    split inside a multi-byte Hangul syllable; such partial-byte cuts decode
    to U+FFFD and are deliberately not counted as character boundaries.  This
    makes the boundary measure comparable across the three strategies.  Token
    counts still reflect the finer byte-level granularity.
    """

    if not text:
        return set()
    if getattr(tokenizer, "exact_char_offsets", False):
        # For exact per-character spans, a token boundary is alignable only
        # where one token ends exactly where the next begins.  Splits inside
        # a character (e.g. several jamo sharing one offset span) are not
        # character boundaries and are excluded.
        encoding = tokenizer.encode_with_offsets(text)
        boundaries: set[int] = set()
        for index in range(len(encoding.offsets) - 1):
            end = encoding.offsets[index][1]
            next_start = encoding.offsets[index + 1][0]
            if end == next_start and 0 < end < len(text):
                boundaries.add(int(end))
        return boundaries
    ids = tokenizer.encode(text)
    boundaries: set[int] = set()
    text_length = len(text)
    for cut in range(1, len(ids)):
        prefix = tokenizer.decode(ids[:cut])
        prefix_length = len(prefix)
        if 0 < prefix_length < text_length and text.startswith(prefix):
            boundaries.add(prefix_length)
    return boundaries


def span_boundaries(
    spans: Iterable[tuple[int, int]], text_length: int
) -> set[int]:
    """All interior start/end character positions of ``spans`` (0 and end excluded)."""

    boundaries: set[int] = set()
    for start, end in spans:
        start, end = int(start), int(end)
        if start < 0 or end < start or end > text_length:
            raise ValueError(
                f"invalid span {(start, end)} for text of length {text_length}"
            )
        if 0 < start < text_length:
            boundaries.add(start)
        if 0 < end < text_length:
            boundaries.add(end)
    return boundaries


def _prf(tp: int, fp: int, fn: int) -> dict[str, Any]:
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )
    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
    }


def boundary_alignment(
    tokenizer: KoreanTokenizerBase,
    examples: Sequence[Any],
    *,
    level: str = "word",
) -> dict[str, Any]:
    """Micro-averaged boundary precision/recall/F1 against gold char spans.

    ``examples`` must expose ``.text`` and either ``.word_spans`` or
    ``.morpheme_spans`` (iterables of ``(start, end)`` character spans in the
    full ``text = prompt + completion``).  Gold boundaries are all interior
    start *and* end positions of the spans.  Predicted boundaries are token
    prefixes that decode to a complete text prefix (see
    :func:`predicted_char_boundaries`).  These char-projected precision /
    recall / F1 values ignore token splits *inside* one character (e.g. jamo
    inside a syllable, or partial UTF-8 bytes).  The additional
    ``all_token_precision`` / ``all_token_recall`` / ``all_token_f1`` fields
    count every one of the ``len(ids) - 1`` token junctions as a boundary
    candidate: a junction matches only if it falls on a gold boundary.  This
    second view exposes oversegmentation inside words/morphemes that the
    character-projected view cannot see.
    """

    if level not in {"word", "morpheme"}:
        raise ValueError("level must be 'word' or 'morpheme'")
    examples = list(examples)
    if not examples:
        raise ValueError("examples must be non-empty")
    span_attr = "word_spans" if level == "word" else "morpheme_spans"
    tp = fp = fn = 0
    n_pred = n_gold = 0
    n_token_boundaries = 0
    for example in examples:
        text = example.text
        gold = span_boundaries(getattr(example, span_attr), len(text))
        predicted = predicted_char_boundaries(tokenizer, text)
        n_token_boundaries += max(0, len(tokenizer.encode(text)) - 1)
        tp += len(predicted & gold)
        fp += len(predicted - gold)
        fn += len(gold - predicted)
        n_pred += len(predicted)
        n_gold += len(gold)
    result: dict[str, Any] = {
        "level": level,
        "n_examples": len(examples),
        "n_predicted": int(n_pred),
        "n_gold": int(n_gold),
        "n_token_boundaries": int(n_token_boundaries),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
    }
    result.update(_prf(tp, fp, fn))
    all_token = _prf(tp, n_token_boundaries - tp, n_gold - tp)
    result["all_token_precision"] = all_token["precision"]
    result["all_token_recall"] = all_token["recall"]
    result["all_token_f1"] = all_token["f1"]
    return result


def _per_text_measures(
    tokenizer: KoreanTokenizerBase, text: str, seen_ids: frozenset[int]
) -> tuple[int, int, int, bool]:
    ids = tokenizer.encode(text)
    n_tokens = len(ids)
    n_unk = sum(1 for token_id in ids if token_id == UNK_TOKEN_ID)
    n_unseen = sum(1 for token_id in ids if token_id not in seen_ids)
    roundtrip = tokenizer.decode(ids) == text
    return n_tokens, n_unk, n_unseen, roundtrip


def _aggregate_measures(
    n_examples: int,
    token_counts: list[int],
    n_unk: int,
    n_unseen: int,
    n_roundtrip: int,
) -> dict[str, Any]:
    total_tokens = int(sum(token_counts))
    ordered = sorted(token_counts)
    if ordered:
        p95_index = max(0, math.ceil(0.95 * len(ordered)) - 1)
        stats = {
            "tokens_total": total_tokens,
            "tokens_mean": float(total_tokens / len(ordered)),
            "tokens_median": float(statistics.median(ordered)),
            "tokens_min": int(ordered[0]),
            "tokens_max": int(ordered[-1]),
            "tokens_p95": int(ordered[p95_index]),
        }
    else:
        stats = {
            "tokens_total": 0,
            "tokens_mean": 0.0,
            "tokens_median": 0.0,
            "tokens_min": 0,
            "tokens_max": 0,
            "tokens_p95": 0,
        }
    stats.update(
        {
            "n_examples": int(n_examples),
            "unk_tokens": int(n_unk),
            "unk_rate": float(n_unk / total_tokens) if total_tokens else 0.0,
            "unseen_tokens": int(n_unseen),
            "unseen_token_rate": (
                float(n_unseen / total_tokens) if total_tokens else 0.0
            ),
            "roundtrip_examples": int(n_roundtrip),
            "roundtrip_rate": (
                float(n_roundtrip / n_examples) if n_examples else 0.0
            ),
        }
    )
    return stats


def _measure_group(
    tokenizer: KoreanTokenizerBase, texts: Sequence[str]
) -> dict[str, Any]:
    seen_ids = tokenizer.seen_ids
    token_counts: list[int] = []
    n_unk = n_unseen = n_roundtrip = 0
    for text in texts:
        n_tokens, unk, unseen, roundtrip = _per_text_measures(
            tokenizer, text, seen_ids
        )
        token_counts.append(n_tokens)
        n_unk += unk
        n_unseen += unseen
        n_roundtrip += int(roundtrip)
    return _aggregate_measures(
        len(texts), token_counts, n_unk, n_unseen, n_roundtrip
    )


def _group_examples(
    examples: Sequence[Any], key_fn: Any
) -> dict[str, list[Any]]:
    groups: dict[str, list[Any]] = {}
    for example in examples:
        key = key_fn(example)
        groups.setdefault(str(key), []).append(example)
    return groups


def evaluate_tokenizer(
    tokenizer: KoreanTokenizerBase,
    examples: Sequence[Any],
    *,
    stress_texts: Iterable[str] = (),
    boundary_max_examples: int | None = None,
) -> dict[str, Any]:
    """Measure one tokenizer on examples exposing text/spans/metadata.

    Required example attributes: ``text``, ``word_spans``, ``morpheme_spans``.
    Optional grouping attributes: ``split``, ``benchmark``, ``length``.
    Returned dictionaries are JSON-serialisable.  ``unk_rate`` is the fraction
    of emitted IDs equal to UNK.  ``unseen_token_rate`` is the fraction of
    emitted IDs that never occurred while encoding the tokenizer-training
    corpus (UNK counts as unseen).  ``roundtrip_rate`` is the fraction of
    examples for which ``decode(encode(text)) == text``.
    """

    examples = list(examples)
    if not examples:
        raise ValueError("examples must be non-empty")
    texts = [example.text for example in examples]
    result: dict[str, Any] = {
        "name": tokenizer.name,
        "kind": tokenizer.kind,
        "vocab": tokenizer.vocab_info(),
        "overall": _measure_group(tokenizer, texts),
        "by_split": {
            key: _measure_group(tokenizer, [example.text for example in group])
            for key, group in _group_examples(
                examples, lambda example: getattr(example, "split", "all")
            ).items()
        },
        "by_benchmark": {
            key: _measure_group(tokenizer, [example.text for example in group])
            for key, group in _group_examples(
                examples, lambda example: getattr(example, "benchmark", "all")
            ).items()
        },
    }
    if all(hasattr(example, "length") for example in examples):
        result["by_length"] = {
            key: _measure_group(tokenizer, [example.text for example in group])
            for key, group in _group_examples(
                examples, lambda example: int(example.length)
            ).items()
        }
    boundary_examples = (
        examples
        if boundary_max_examples is None
        else examples[: max(0, int(boundary_max_examples))]
    )
    result["boundaries"] = {
        "n_examples": len(boundary_examples),
        "word": boundary_alignment(tokenizer, boundary_examples, level="word"),
        "morpheme": boundary_alignment(
            tokenizer, boundary_examples, level="morpheme"
        ),
    }
    stress = [str(text) for text in stress_texts]
    if stress:
        result["stress"] = _measure_group(tokenizer, stress)
    return result


def evaluate_tokenizers(
    tokenizers: Mapping[str, KoreanTokenizerBase],
    examples: Sequence[Any],
    *,
    stress_texts: Iterable[str] = (),
    boundary_max_examples: int | None = None,
) -> dict[str, dict[str, Any]]:
    """Run :func:`evaluate_tokenizer` for every strategy in ``tokenizers``."""

    return {
        key: evaluate_tokenizer(
            tokenizer,
            examples,
            stress_texts=stress_texts,
            boundary_max_examples=boundary_max_examples,
        )
        for key, tokenizer in tokenizers.items()
    }


__all__ = [
    "SPECIAL_TOKENS",
    "PAD_TOKEN_ID",
    "UNK_TOKEN_ID",
    "BOS_TOKEN_ID",
    "EOS_TOKEN_ID",
    "SPECIAL_TOKEN_IDS",
    "TokenizedText",
    "KoreanTokenizerBase",
    "SyllableTokenizer",
    "JamoTokenizer",
    "BPETokenizer",
    "decompose_jamo",
    "compose_jamo",
    "build_pilot_tokenizers",
    "token_length_stats",
    "predicted_char_boundaries",
    "span_boundaries",
    "boundary_alignment",
    "evaluate_tokenizer",
    "evaluate_tokenizers",
]
