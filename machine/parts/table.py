"""A grid of numbers that training changes."""

from typing import Tuple
import random
from ..shapes import Back, Grid

from .maths import add, score_all

class Table:
    """A grid of numbers the machine learns (v), with room beside it for the blame (b) and Adam's memory (m, s).

    Example:
        ```python
        from machine.parts.table import Table
        t = Table([[1.0, 2.0], [3.0, 4.0]])
        t.v                               # → [[1.0, 2.0], [3.0, 4.0]]
        t.b                               # → [[0.0, 0.0], [0.0, 0.0]]
        ```
    """
    def __init__(self, rows: Grid) -> None:
        """Keep the numbers, and make zeros of the same shape for the blame and the memory.

        Args:
            rows: a list of lists

        Example:
            ```python
            from machine.parts.table import Table
            t = Table([[5.0, 6.0]])
            t.b, t.m, t.s                     # → ([[0.0, 0.0]], [[0.0, 0.0]], [[0.0, 0.0]])
            ```
        """
        self.v = rows
        self.b, self.m, self.s = [[[0.0] * len(row) for row in rows] for _ in range(3)]

def random_table(r: random.Random, rows: int, width: int, size: float) -> Table:
    """A table of random numbers between -size and size.

    Args:
        r: a random number maker
        rows: how many rows
        width: how many numbers in a row
        size: how big they may be

    Returns:
        a Table

    Example:
        ```python
        import random
        from machine.parts.table import random_table
        t = random_table(random.Random(1), 2, 3, 0.5)
        [[round(x, 3) for x in row] for row in t.v]
        # → [[-0.366, 0.347, 0.264], [-0.245, -0.005, -0.051]]
        ```
    """
    return Table([[r.uniform(-size, size) for _ in range(width)] for _ in range(rows)])

def grid_times(x: Grid, grid: Table) -> Tuple[Grid, Back]:                    # every word times a grid
    """Send every word through a grid: each new number is the word's dot with one column.

    Args:
        x: a list of words
        grid: a Table

    Returns:
        the new words, and a function that sends blame back into the grid and to the words

    Example:
        ```python
        from machine.parts.table import Table, grid_times
        grid = Table([[1.0, 0.0], [0.0, 2.0]])
        out, back = grid_times([[3.0, 4.0]], grid)
        out                               # → [[3.0, 8.0]]
        back([[1.0, 1.0]])                # → [[1.0, 2.0]]
        grid.b                            # → [[3.0, 3.0], [4.0, 4.0]]
        ```
    """
    columns = list(zip(*grid.v))
    out = [score_all(columns, word) for word in x]
    def grid_times_back(out_b: Grid) -> Grid:
        # blame of a grid number: input number x result blame, added over the words
        b_columns = list(zip(*out_b))
        for row, column in zip(grid.b, zip(*x)):
            row[:] = add(row, score_all(b_columns, column))
        # the blame that goes back to each word
        return [score_all(grid.v, o) for o in out_b]
    return out, grid_times_back
