"""A smarter way to change the numbers, called Adam."""

from typing import Sequence
from .table import Table

import math

def adam(tables: Sequence[Table], steps: int, count: int, step: float = 0.01) -> None:
    """A smarter step than "old - step x blame": it remembers the recent blame of each number (Adam).

    Args:
        tables: the tables to change
        steps: which change this is, from 1
        count: how many guesses the blame was added over
        step: how big

    Example:
        ```python
        from machine.parts.adam import adam
        from machine.parts.table import Table
        t = Table([[1.0, 1.0]])
        t.b = [[2.0, -0.5]]
        adam([t], steps=1, count=1, step=0.1)
        [round(x, 3) for x in t.v[0]]     # → [0.9, 1.1]
        t.b                               # → [[0.0, 0.0]]
        ```
    """
    fix1, fix2 = 1 - 0.9 ** steps, 1 - 0.999 ** steps
    for t in tables:
        for row, g_row, m_row, s_row in zip(t.v, t.b, t.m, t.s):
            for d, total in enumerate(g_row):
                g = total / count                   # the average blame
                m_row[d] = 0.9 * m_row[d] + 0.1 * g
                s_row[d] = 0.999 * s_row[d] + 0.001 * g * g
                row[d] -= step * (m_row[d] / fix1) / (math.sqrt(s_row[d] / fix2) + 1e-8)
                g_row[d] = 0.0
