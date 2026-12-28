"""The five kinds of machine you can make. Type Kinds. to see them all."""

from enum import Enum


class Kinds(str, Enum):
    """The five kinds of machine you can make. Type Kinds. to see them all.

    The choices:
        Kinds.COUNTING      counts what came next; the simplest
        Kinds.AVERAGE       a card per letter, averaged; the default
        Kinds.JOINED        cards end to end, so order counts
        Kinds.ATTENTION     letters choose what to take from earlier ones
        Kinds.TRANSFORMER   attention in blocks; the strongest and slowest

    Each one is also its name as text, so Kinds.JOINED and "joined" do the same.

    Example:
        >>> from machine import Machine, Kinds
        >>> Machine(Kinds.JOINED).kind
        'joined'
        >>> for kind in Kinds:
        ...     print(kind)
        counting
        average
        joined
        attention
        transformer
    """

    COUNTING = "counting"
    """Counts which letter came after each clue. No cards: the simplest one. Looks back 1 letter."""

    AVERAGE = "average"
    """A card of numbers for every letter; the clue's cards are averaged, so order does not count.
    The default."""

    JOINED = "joined"
    """The clue's cards put end to end, so order counts. This is the kind Sankofa-8 is."""

    ATTENTION = "attention"
    """Every letter chooses how much to take from the letters before it."""

    TRANSFORMER = "transformer"
    """Attention and a little thinking, stacked in blocks. The strongest, and the slowest to train."""

    def __str__(self) -> str:
        return self.value
