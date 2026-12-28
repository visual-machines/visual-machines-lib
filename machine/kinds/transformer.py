"""The transformer."""

from typing import List, Tuple
import random
from ..shapes import Grid, Kept, LookBack, StackBack

from ..parts.table import Table
from ..parts.block import Block
from ..parts.normalise import normalise
from . import attention

class Brain(attention.Brain):
    """The transformer: attention, then a small thinking layer, stacked in blocks.
    It works like the attention machine, so every method of that one is here too.

    Example:
        ```python
        m = Machine(Kinds.TRANSFORMER, letters=COURSE_LETTERS)
        len(m.brain.stack), m.brain.size()    # → (2, 6688)
        ```
    """
    DEFAULTS = dict(attention.Brain.DEFAULTS, blocks=2)
    NAME = "transformer"
    SWITCHES = attention.Brain.SWITCHES + ("think", "zero_rule", "add", "normalise")
    MORE = ("uses",)

    def build(self, r: random.Random, D: int) -> None:
        """Make the blocks, and the last tidy-up before the answer.

        Args:
            r: a random number maker
            D: how many numbers per card

        Example:
            ```python
            m = Machine(Kinds.TRANSFORMER, blocks=3, letters="abc")
            len(m.brain.stack)                # → 3
            ```
        """
        m = self.m
        self.stack = [Block(r, D, m.add, m.normalise, m.heads, m.think, m.zero_rule, m.mask, m.divide)
                      for _ in range(m.blocks)]
        self.order = self.stack * m.uses    # the way through: with uses=2 the same blocks come again
        self.last = (Table([[1.0] * D]), Table([[0.0] * D])) if m.normalise else ()   # one more normalise, at the end
        self.tables = [self.cards, self.places, self.answers] + [t for b in self.stack for t in b.tables]
        self.tables += list(self.last)

    def run(self, x: Grid) -> Tuple[Grid, StackBack]:
        """Send the words through every block in turn.

        Args:
            x: one list of numbers for each letter

        Returns:
            the new lists, and a function that sends blame back

        Example:
            ```python
            m = Machine(Kinds.TRANSFORMER, numbers_per_card=4, heads=2, letters="abc")
            out, back = m.brain.run([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])
            len(out), len(out[0]), len(back.shares)    # → (2, 4, 2)
            ```
        """
        backs = []
        for block in self.order:
            x, back = block.run(x)
            backs.append(back)
        back_last = lambda b: b
        if self.last:
            x, back_last = normalise(x, *self.last)
        def back(blame: Grid) -> Grid:
            blame = back_last(blame)
            for b in reversed(backs):
                blame = b(blame)
            return blame
        back.shares, back.looks = [b.shares for b in backs], [b.look for b in backs]
        return x, back

    def run_one(self, word: Grid, kept: List[Kept]) -> Grid:
        """One new word through every block in turn, with what each look kept.

        Args:
            word: the new word, as a row of one word
            kept: one pair of labels and contents for each look

        Returns:
            the new list for this word, as a row of one word
        """
        for block, mine in zip(self.order, kept):
            word = block.run_one(word, mine)
        return normalise(word, *self.last)[0] if self.last else word

    def holders(self) -> list:
        """What holds the three grids of each block: the blocks.

        Returns:
            a list of things with .grids
        """
        return self.stack

    def looks(self, back: StackBack) -> List[LookBack]:
        """The way back of every look.

        Args:
            back: what forward() gave last

        Returns:
            a list with one function for each look
        """
        return back.looks

    def look_shares(self, back: StackBack) -> List[List[Grid]]:
        """The shares of every block's look.

        Args:
            back: what forward() gave

        Returns:
            block, then head, then letter, then the shares

        Example:
            ```python
            m = Machine(Kinds.TRANSFORMER, numbers_per_card=4, heads=2, letters="abc")
            _, _, back = m.brain.forward([0, 1])
            len(m.brain.look_shares(back))    # → 2
            ```
        """
        return back.shares                  # one list for every block

    def look_input(self, x: Grid, block: int) -> Tuple[Grid, Block]:
        """The words as one block's look reads them, and that block. machine.look uses this.

        Args:
            x: the cards of the clue, with their place cards
            block: which block, from 1. With uses=2 the counting goes on: after the last block comes the first again

        Returns:
            the words going into the look, and the block
        """
        for b in self.order[:block - 1]:
            x = b.run(x)[0]
        chosen = self.order[block - 1]
        if chosen.norm_on:
            x = normalise(x, *chosen.norms[0])[0]
        return x, chosen
