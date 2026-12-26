"""E-CoRe-4B: Qwen3.5-4B backbone plus an adaptive verified-candidate controller."""

from .runtime import ECoRe4B, extract_numeric_answer, normalize_number

__all__ = ["ECoRe4B", "extract_numeric_answer", "normalize_number"]
