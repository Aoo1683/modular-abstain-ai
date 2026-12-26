"""HANGUL-CORE: a separate, modular Korean thinking-core research prototype.

This package is intentionally independent of the earlier ``ecore_lite``
checkpoints and models.  Its first vertical slice separates:

* ``knowledge``  -- Korean surface vocabulary, operation aliases and rule tables
* ``cores``      -- a small learned state-transition core that sees symbols only
* ``realizer``   -- Korean thought/answer realization
* ``verifier``   -- rule-grounded checking of Korean thought traces
* ``orchestrator`` -- composition of the modules behind a Korean prompt API
"""

from .knowledge import (
    KoreanKnowledgePack,
    KnowledgePackError,
    PromptParseError,
    ParsedColorPrompt,
    StateEntry,
    OperationEntry,
    SurfaceSpec,
    load_knowledge,
)

__all__ = [
    "KoreanKnowledgePack",
    "KnowledgePackError",
    "PromptParseError",
    "ParsedColorPrompt",
    "StateEntry",
    "OperationEntry",
    "SurfaceSpec",
    "load_knowledge",
]

__version__ = "0.0.1"
