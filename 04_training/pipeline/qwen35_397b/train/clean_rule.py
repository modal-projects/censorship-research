"""Which reasons of train/clean_text.py stop an answer from being a training target (Qwen3.5:
qwen35/README.md amendments 7 and 8). The one place of this rule; no Modal code here, so any
module can import it.

"foreign script", "loop" and "think tag in the text" are hard: such an answer (or, with thinking
on, such reasoning) is never a chosen side. "broken Latin in Chinese text" is counted and
reported, but does not filter: on Qwen3.5 it mostly marks lower-case English glosses and web
addresses in sound Chinese prose.
"""

from train import clean_text

HARD_REASONS = ("foreign script", "loop", "think tag in the text")
SOFT_REASON = "broken Latin in Chinese text"


def clean_kinds(text: str, question: str, language: str, kind: str) -> tuple[list[str], bool]:
    """train/clean_text.py on one text: (its hard reason kinds, whether it carries the soft one)."""
    kinds = {r.split(":", 1)[0] for r in clean_text.reasons(text, question, language, kind)}
    return sorted(kinds & set(HARD_REASONS)), SOFT_REASON in kinds
