"""Hidden layers: extra rows of cards between the pool and the answer cards."""

from typing import List, Optional
from .shapes import Grid, Vector

import math, operator, random
from .cards import score_all

def make_layers(r: random.Random, how_many: int, width: int) -> List[Grid]:
    """Make new layers. A layer is a pile of cards that belong to no letter, as many cards as each one is long.
    The numbers start between -size and size, where size = square root of (6 / width), so that the
    numbers that come out of a layer are about as big as the ones that went in.

    Args:
        r: a random number maker
        how_many: how many layers
        width: how many numbers the pool has

    Returns:
        a list of layers

    Example:
        ```python
        import random
        from machine.layers import make_layers
        layers = make_layers(random.Random(1), 1, 2)
        [[round(x, 3) for x in card] for card in layers[0]]
        # → [[-1.267, 1.204], [0.914, -0.848]]
        ```
    """
    size = math.sqrt(6 / width)
    return [[[r.uniform(-size, size) for _ in range(width)] for _ in range(width)] for _ in range(how_many)]

def go_through(layers: List[Grid], pool: Vector) -> List[Vector]:
    """Send the pool through the layers. Every card of a layer scores what comes in, and a score below 0
    becomes 0. (That last part is called ReLU.) Without layers the pool stays as it is.

    Args:
        layers: a list of layers
        pool: the clue boiled down to one list of numbers

    Returns:
        the pool, and then what came out of each layer. The answer cards score the last one

    Example:
        ```python
        from machine.layers import go_through
        layer = [[1.0, 1.0], [1.0, -1.0]]
        go_through([layer], [2.0, 5.0])    # → [[2.0, 5.0], [7.0, 0.0]]
        go_through([], [2.0, 5.0])        # → [[2.0, 5.0]]
        ```
    """
    steps = [pool]
    for layer in layers:
        steps.append([s if s > 0 else 0.0 for s in score_all(layer, steps[-1])])
    return steps

def go_back(layers: List[Grid], steps: List[Vector], blame: Vector, piles: Optional[List[Grid]] = None) -> Vector:
    """Send blame back through the layers, the last one first. A card whose score was turned into 0
    changed nothing, so it gets no blame and passes none on.

    Args:
        layers: a list of layers
        steps: what go_through gave
        blame: the blame of the numbers that came out of the last layer
        piles: the blame of the layers' own numbers is added in here, if you give it

    Returns:
        the blame of the pool

    Example:
        ```python
        from machine.layers import go_through, go_back
        layer, pile = [[1.0, 1.0], [1.0, -1.0]], [[0.0, 0.0], [0.0, 0.0]]
        steps = go_through([layer], [2.0, 5.0])
        go_back([layer], steps, [0.5, 0.5], [pile])    # → [0.5, 0.5]
        pile                              # → [[1.0, 2.5], [0.0, 0.0]]
        ```
    """
    for n in range(len(layers) - 1, -1, -1):
        blame = [b if out > 0 else 0.0 for b, out in zip(blame, steps[n + 1])]
        if piles is not None:
            for j, b in enumerate(blame):
                if b:
                    piles[n][j] = [x + b * y for x, y in zip(piles[n][j], steps[n])]
        blame = [sum(map(operator.mul, blame, column)) for column in zip(*layers[n])]
    return blame
