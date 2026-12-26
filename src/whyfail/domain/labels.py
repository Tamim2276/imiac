"""The season label that an agent sees. The data of a case stays the same."""

from dataclasses import dataclass
from enum import StrEnum


class LabelKind(StrEnum):
    TRUE = "true"
    FAMOUS_WRONG = "famous_wrong"
    QUIET_WRONG = "quiet_wrong"
    HIDDEN = "hidden"
    CHOSEN = "chosen"  # typed by hand, only to try something out


@dataclass(frozen=True)
class Label:
    """A season name to show, or no season if the label is hidden.

    `fact` is one true sentence about the season. Only the fact test uses it.
    """

    kind: LabelKind
    season: str | None = None
    fact: str | None = None

    def __post_init__(self) -> None:
        if (self.kind is LabelKind.HIDDEN) != (self.season is None):
            raise ValueError("a hidden label has no season, and every other label needs one")
        if self.fact is not None and self.season is None:
            raise ValueError("a hidden label cannot have a fact, because it reveals the season")
