"""Keep the numbers of each word at a steady size."""

from typing import Tuple
from ..shapes import Back, Grid
from .table import Table

import math
from .maths import add, multiply, dot

def normalise(x: Grid, scale: Table, shift: Table) -> Tuple[Grid, Back]:
    """Tidy each word so its numbers average 0 and are spread about 1, then scale and shift them.

    Args:
        x: a list of words
        scale: a table with one row
        shift: a table with one row

    Returns:
        the tidied words, and a function that sends blame back

    Example:
        ```python
        from machine.parts.normalise import normalise
        from machine.parts.table import Table
        scale, shift = Table([[1.0, 1.0, 1.0]]), Table([[0.0, 0.0, 0.0]])
        out, back = normalise([[10.0, 20.0, 30.0]], scale, shift)
        [round(a, 3) for a in out[0]]     # → [-1.225, 0.0, 1.225]
        ```
    """
    out, kept = [], []
    for word in x:
        average = sum(word) / len(word)
        spread = math.sqrt(sum((a - average) ** 2 for a in word) / len(word) + 1e-5)
        z = [(a - average) / spread for a in word]
        kept.append((z, spread))
        out.append(add(multiply(scale.v[0], z), shift.v[0]))
    def normalise_back(out_b: Grid) -> Grid:
        x_b = []
        for blame, (z, spread) in zip(out_b, kept):
            scale.b[0] = add(scale.b[0], multiply(blame, z))
            shift.b[0] = add(shift.b[0], blame)
            g = multiply(blame, scale.v[0])
            average, along = sum(g) / len(g), dot(g, z) / len(g)
            x_b.append([(a - average - v * along) / spread for a, v in zip(g, z)])
        return x_b
    return out, normalise_back
