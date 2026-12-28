"""The transformer."""

from typing import List, Tuple
import random
from ..shapes import Grid, StackBack

from ..parts.table import Table
from ..parts.block import Block
from ..parts.normalise import normalise
from . import attention

class Brain(attention.Brain):
    """The transformer: attention, then a small thinking layer, stacked in blocks.
    It works like the attention machine, so every method of that one is here too.

    Example:
        >>> from machine import Machine, COURSE_LETTERS, Kinds
        >>> m = Machine(Kinds.TRANSFORMER, letters=COURSE_LETTERS)
        >>> len(m.brain.stack), m.brain.size()
        (2, 6688)
    """
    DEFAULTS = dict(attention.Brain.DEFAULTS, blocks=2)
    NAME = "transformer"

    def build(self, r: random.Random, D: int) -> None:
        """Make the blocks, and the last tidy-up before the answer.

        Args:
            r: a random number maker
            D: how many numbers per card

        Example:
            >>> from machine import Machine, Kinds
            >>> m = Machine(Kinds.TRANSFORMER, blocks=3, letters="abc")
            >>> len(m.brain.stack)
            3
        """
        self.stack = [Block(r, D, True, True, self.m.heads) for _ in range(self.m.blocks)]
        self.last = (Table([[1.0] * D]), Table([[0.0] * D]))        # one more normalise, at the end
        self.tables = [self.cards, self.places, self.answers] + [t for b in self.stack for t in b.tables]
        self.tables += list(self.last)

    def run(self, x: Grid) -> Tuple[Grid, StackBack]:
        """Send the words through every block in turn.

        Args:
            x: one list of numbers for each letter

        Returns:
            the new lists, and a function that sends blame back

        Example:
            >>> from machine import Machine, Kinds
            >>> m = Machine(Kinds.TRANSFORMER, numbers_per_card=4, heads=2, letters="abc")
            >>> out, back = m.brain.run([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])
            >>> len(out), len(out[0]), len(back.shares)
            (2, 4, 2)
        """
        backs = []
        for block in self.stack:
            x, back = block.run(x)
            backs.append(back)
        x, back_last = normalise(x, *self.last)
        def back(blame: Grid) -> Grid:
            blame = back_last(blame)
            for b in reversed(backs):
                blame = b(blame)
            return blame
        back.shares = [b.shares for b in backs]
        return x, back

    def look_shares(self, back: StackBack) -> List[List[Grid]]:
        """The shares of every block's look.

        Args:
            back: what forward() gave

        Returns:
            block, then head, then letter, then the shares

        Example:
            >>> from machine import Machine, Kinds
            >>> m = Machine(Kinds.TRANSFORMER, numbers_per_card=4, heads=2, letters="abc")
            >>> _, _, back = m.brain.forward([0, 1])
            >>> len(m.brain.look_shares(back))
            2
        """
        return back.shares                  # one list for every block
