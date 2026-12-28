"""One transformer block: look, then think."""

from typing import Callable, Tuple
import random
from ..shapes import Back, Grid, Kept, LookBack

from .maths import add_words
from .table import Table, random_table
from .look import look, look_one
from .think import think
from .normalise import normalise

class Block:                                # one block: look, then think
    """One transformer block: a look at the other letters, then a little thinking about each one.

    Example:
        ```python
        import random
        from machine.parts.block import Block
        block = Block(random.Random(1), 4, add_on=True, norm_on=True, heads=2)
        out, back = block.run([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])
        len(out), len(out[0])             # → (2, 4)
        ```
    """
    def __init__(self, r: random.Random, D: int, add_on: bool, norm_on: bool, heads: int = 4,
                 think_on: bool = True, zero_rule: bool = True, mask: bool = True, divide: bool = True) -> None:
        """Make the block's grids of random numbers.

        Args:
            r: a random number maker
            D: how many numbers per card
            add_on: add the input back on after each part
            norm_on: tidy the numbers before each part
            heads: looks side by side
            think_on: do the think step after the look
            zero_rule: in the think step, a number below 0 becomes 0
            mask: hide the later words
            divide: divide the look scores

        Example:
            ```python
            import random
            from machine.parts.block import Block
            block = Block(random.Random(1), 4, True, True, heads=2)
            len(block.grids), len(block.tables)    # → (3, 9)
            ```
        """
        self.add_on, self.norm_on, self.heads = add_on, norm_on, heads
        self.think_on, self.zero_rule, self.mask, self.divide = think_on, zero_rule, mask, divide
        self.grids = [random_table(r, D, D, 0.3) for _ in range(3)]      # ask, label, content
        self.tables = list(self.grids)
        if think_on:
            self.think1 = random_table(r, D, 4 * D, 0.3)
            self.think2 = random_table(r, 4 * D, D, 0.3)
            self.tables += [self.think1, self.think2]
        if norm_on:                         # a scale and a shift for every number: 1 and 0 at the start
            self.norms = [(Table([[1.0] * D]), Table([[0.0] * D])) for _ in range(2 if think_on else 1)]
            self.tables += [t for pair in self.norms for t in pair]

    def step(self, x: Grid, work: Callable[[Grid], Tuple[Grid, Back]], norm: int) -> Tuple[Grid, Back, Back]:
        """One part of a block: tidy, do the work, add the input back on.

        Args:
            x: the words
            work: the part to do, a function
            norm: which tidy-up to use, 0 or 1

        Returns:
            the new words, a function that sends blame back, and the work's own

        Example:
            ```python
            import random
            from machine.parts.block import Block
            block = Block(random.Random(1), 2, add_on=True, norm_on=False, heads=1)
            out, back, _ = block.step([[1.0, 2.0]], lambda y: (y, lambda b: b), 0)
            out                               # → [[2.0, 4.0]]
            ```
        """
        y, back_norm = x, lambda b: b
        if self.norm_on:
            y, back_norm = normalise(x, *self.norms[norm])
        y, back_work = work(y)
        if self.add_on:
            y = add_words(x, y)             # x = x + step(x)
        def step_back(y_b: Grid) -> Grid:
            x_b = back_norm(back_work(y_b))
            return add_words(y_b, x_b) if self.add_on else x_b
        return y, step_back, back_work

    def run(self, x: Grid) -> Tuple[Grid, LookBack]:
        """Send the words through the look, then the thinking.

        Args:
            x: one list of numbers for each letter

        Returns:
            the new lists, and a function that sends blame back

        Example:
            ```python
            import random
            from machine.parts.block import Block
            block = Block(random.Random(1), 4, True, True, heads=2)
            out, back = block.run([[1.0, 0.0, 0.0, 0.0]])
            len(back(out)), len(back.shares)    # → (1, 2)
            ```
        """
        x, back_look, work = self.step(x, lambda y: look(y, self.grids, self.heads, self.mask, self.divide), 0)
        back_think = lambda b: b
        if self.think_on:
            x, back_think, _ = self.step(x, lambda y: think(y, self.think1, self.think2, self.zero_rule), 1)
        def block_back(x_b: Grid) -> Grid:
            return back_look(back_think(x_b))
        block_back.shares, block_back.look = work.shares, work
        return x, block_back

    def run_one(self, word: Grid, kept: Kept) -> Grid:
        """Send ONE new word through the block, with the kept labels and contents of the words before it.

        Args:
            word: the new word, as a row of one word
            kept: what this block kept. The new label and content are added to it

        Returns:
            the new list for this word, as a row of one word

        Example:
            ```python
            import random
            from machine.parts.block import Block
            block, kept = Block(random.Random(1), 4, True, True, heads=2), ([], [])
            words = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]]
            [block.run_one([word], kept)[0] for word in words] == block.run(words)[0]    # → True
            ```
        """
        no_blame = lambda b: b              # writing sends no blame back
        word = self.step(word, lambda y: (look_one(y, self.grids, self.heads, self.divide, kept), no_blame), 0)[0]
        if self.think_on:
            word = self.step(word, lambda y: think(y, self.think1, self.think2, self.zero_rule), 1)[0]
        return word
