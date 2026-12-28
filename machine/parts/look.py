"""Look: attention."""

from typing import Sequence, Tuple
from ..shapes import Grid, LookBack
from .table import Table

import math
from .maths import add, times, dot, add_words, score_all, mix, softmax
from .table import grid_times

def look(x: Grid, grids: Sequence[Table], heads: int = 4, mask: bool = True, divide: bool = True) -> Tuple[Grid, LookBack]:
    """Attention. Each word asks a question, each word has a label and a content. A word takes more
    content from the words whose label fits its question. It only looks at itself and earlier words.

    Args:
        x: one list of numbers for each letter
        grids: three tables: ask, label, content
        heads: looks side by side
        mask: hide the later words
        divide: divide the look scores by the square root of the numbers per head

    Returns:
        the new lists, and a function that sends blame back; its .shares says who looked where

    Example:
        ```python
        import random
        from machine.parts.look import look
        from machine.parts.table import random_table
        r = random.Random(1)
        grids = [random_table(r, 4, 4, 0.3) for _ in range(3)]
        out, back = look([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], grids, heads=2)
        len(out), len(out[0])             # → (2, 4)
        [[round(s, 2) for s in row] for row in back.shares[0]]    # → [[1.0], [0.5, 0.5]]
        ```
    """
    (ask, back_ask), (label, back_label), (content, back_content) = [grid_times(x, g) for g in grids]
    D = len(x[0])
    if D % heads:
        raise ValueError("D must divide evenly by the number of heads")
    small = D // heads
    root = math.sqrt(small) if divide else 1.0
    out, shares = [[] for _ in x], []
    for a in range(0, D, small):            # one head at a time
        b = a + small
        contents = [c[a:b] for c in content]
        shares.append([])
        for i in range(len(x)):
            s = softmax([dot(ask[i][a:b], label[j][a:b]) / root for j in range(i + 1 if mask else len(x))])
            shares[-1].append(s)
            out[i] += mix(s, contents)
    def look_back(out_b: Grid) -> Grid:
        ask_b, label_b, content_b = [[[0.0] * D for _ in x] for _ in range(3)]
        for h, a in enumerate(range(0, D, small)):
            b = a + small
            for i, s in enumerate(shares[h]):
                pool_b = out_b[i][a:b]
                pull = score_all([content[j][a:b] for j in range(len(s))], pool_b)
                usual = dot(s, pull)
                for j, share in enumerate(s):
                    score_b = share * (pull[j] - usual) / root
                    ask_b[i][a:b] = add(ask_b[i][a:b], times(label[j][a:b], score_b))
                    label_b[j][a:b] = add(label_b[j][a:b], times(ask[i][a:b], score_b))
                    content_b[j][a:b] = add(content_b[j][a:b], times(pool_b, share))
        return add_words(add_words(back_ask(ask_b), back_label(label_b)), back_content(content_b))
    look_back.shares = shares
    return out, look_back
