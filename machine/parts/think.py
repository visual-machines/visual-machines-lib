"""Think: a grid, ReLU, and a second grid."""

from typing import Tuple
from ..shapes import Back, Grid
from .table import Table

from .table import grid_times

def relu(x: Grid) -> Tuple[Grid, Back]:                                # a negative number becomes 0
    """Keep the numbers above 0 and turn the rest into 0.

    Args:
        x: a list of words

    Returns:
        the new words, and a function that sends blame back

    Example:
        ```python
        from machine.parts.think import relu
        out, back = relu([[2.0, -3.0, 0.5]])
        out                               # → [[2.0, 0.0, 0.5]]
        back([[1.0, 1.0, 1.0]])           # → [[1.0, 0.0, 1.0]]
        ```
    """
    out = [[a if a > 0 else 0.0 for a in word] for word in x]
    def relu_back(out_b: Grid) -> Grid:
        return [[g if a > 0 else 0.0 for a, g in zip(word, blame)] for word, blame in zip(x, out_b)]
    return out, relu_back

def think(x: Grid, grid1: Table, grid2: Table, use_relu: bool = True) -> Tuple[Grid, Back]:  # grid, ReLU, grid, for each word alone
    """The thinking layer: through one grid, drop what is below 0, through a second grid.

    Args:
        x: a list of words
        grid1: the first table
        grid2: the second table
        use_relu: leave the negatives in when False

    Returns:
        the new words, and a function that sends blame back

    Example:
        ```python
        from machine.parts.table import Table
        from machine.parts.think import think
        one = Table([[1.0, 0.0], [0.0, 1.0]])
        flip = Table([[0.0, 1.0], [1.0, 0.0]])
        think([[5.0, -2.0]], one, flip)[0]    # → [[0.0, 5.0]]
        think([[5.0, -2.0]], one, flip, use_relu=False)[0]    # → [[-2.0, 5.0]]
        ```
    """
    h, back1 = grid_times(x, grid1)
    back_relu = lambda b: b
    if use_relu:
        h, back_relu = relu(h)
    out, back2 = grid_times(h, grid2)
    return out, lambda out_b: back1(back_relu(back2(out_b)))
