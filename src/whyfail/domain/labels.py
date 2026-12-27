"""The season label that an agent sees. The data of a case stays the same."""

from dataclasses import dataclass
from enum import StrEnum


class LabelKind(StrEnum):
    """The first four are the main ones. The others are small extra tests."""

    TRUE = "true"
    FAMOUS_WRONG = "famous_wrong"
    QUIET_WRONG = "quiet_wrong"
    HIDDEN = "hidden"
    FAMOUS_WRONG_WITH_FACT = "famous_wrong_with_fact"  # does an LLM only need to know the fact?
    HIDDEN_OTHER_WORDS = "hidden_other_words"  # how much do unimportant words change?
    CHOSEN = "chosen"  # typed by hand, only to try something out


_WITHOUT_SEASON = (LabelKind.HIDDEN, LabelKind.HIDDEN_OTHER_WORDS)


@dataclass(frozen=True)
class Label:
    """A season name to show, or no season if the label is hidden.

    `fact` is one true sentence about the season. Only the fact test uses it.
    """

    kind: LabelKind
    season: str | None = None
    fact: str | None = None

    def __post_init__(self) -> None:
        if (self.kind in _WITHOUT_SEASON) != (self.season is None):
            raise ValueError("a hidden label has no season, and every other label needs one")
        if (self.kind is LabelKind.FAMOUS_WRONG_WITH_FACT) and not self.fact:
            raise ValueError("the fact test needs a fact")
        if self.fact is not None and self.season is None:
            raise ValueError("a hidden label cannot have a fact, because it reveals the season")
