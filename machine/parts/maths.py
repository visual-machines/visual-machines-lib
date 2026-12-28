"""The small maths on lists of numbers."""

from typing import Sequence
from ..shapes import Grid, Vector

import math
from operator import mul

def add(a: Vector, b: Vector) -> Vector:                              # add two lists, number by number
    """Add two lists, place by place.

    Args:
        a: a list of numbers
        b: another, as long

    Returns:
        a new list

    Example:
        ```python
        from machine.parts.maths import add
        add([1, 2, 3], [10, 20, 30])      # → [11, 22, 33]
        ```
    """
    return [x + y for x, y in zip(a, b)]

def multiply(a: Vector, b: Vector) -> Vector:                         # multiply two lists, number by number
    """Multiply two lists, place by place.

    Args:
        a: a list of numbers
        b: another, as long

    Returns:
        a new list

    Example:
        ```python
        from machine.parts.maths import multiply
        multiply([1, 2, 3], [10, 20, 30])    # → [10, 40, 90]
        ```
    """
    return [x * y for x, y in zip(a, b)]

def times(a: Vector, k: float) -> Vector:                            # every number times k
    """Multiply every number by the same one.

    Args:
        a: a list of numbers
        k: the number

    Returns:
        a new list

    Example:
        ```python
        from machine.parts.maths import times
        times([1, 2, 3], 10)              # → [10, 20, 30]
        ```
    """
    return [x * k for x in a]

multiplications = 0                     # how many dot has done so far. machine.write reads it before and after a guess

def dot(a: Vector, b: Vector) -> float:                              # multiply the pairs and add them
    """Multiply place by place, then add it all up: one number that says how alike two lists point.

    Args:
        a: a list of numbers
        b: another, as long

    Returns:
        one number

    Example:
        ```python
        from machine.parts.maths import dot
        dot([1, 2, 3], [10, 20, 30])      # → 140
        ```
    """
    global multiplications
    multiplications += len(a)
    return sum(map(mul, a, b))

def add_words(x: Grid, y: Grid) -> Grid:                        # add two lists of words, number by number
    """Add two rows of words, word by word.

    Args:
        x: a list of lists
        y: another of the same shape

    Returns:
        a new list of lists

    Example:
        ```python
        from machine.parts.maths import add_words
        add_words([[1, 2], [3, 4]], [[10, 20], [30, 40]])    # → [[11, 22], [33, 44]]
        ```
    """
    return [add(a, b) for a, b in zip(x, y)]

def score_all(cards: Grid, word: Vector) -> Vector:                    # one score for each card: the card dot the word
    """The dot of one word with every card.

    Args:
        cards: a list of cards
        word: a list of numbers

    Returns:
        one score for each card

    Example:
        ```python
        from machine.parts.maths import score_all
        score_all([[1, 0], [0, 1], [1, 1]], [5, 7])    # → [5, 7, 12]
        ```
    """
    return [dot(card, word) for card in cards]

def mix(shares: Vector, cards: Grid) -> Vector:                     # that share of each card, added up
    """Blend cards together, taking each one by its share.

    Args:
        shares: one for each card
        cards: the cards

    Returns:
        one blended card

    Example:
        ```python
        from machine.parts.maths import mix
        mix([0.75, 0.25], [[4.0, 0.0], [0.0, 8.0]])    # → [3.0, 2.0]
        ```
    """
    return [dot(shares, column) for column in zip(*cards)]

def card_times_grid(card: Vector, grid: Grid) -> Vector:            # one card through a grid: a dot for each column
                                            # (the same sum as mix, used for a different job)
    """Turn one card into another by scoring it against each column of a grid.

    Args:
        card: a list of numbers
        grid: a list of rows

    Returns:
        a new list, one number per column

    Example:
        ```python
        from machine.parts.maths import card_times_grid
        card_times_grid([1, 2], [[1, 0, 1], [0, 1, 1]])    # → [1, 2, 3]
        ```
    """
    return [dot(card, column) for column in zip(*grid)]

def softmax(scores: Sequence[float]) -> Vector:                        # scores become shares that add up to 1
    """Scores into shares that add up to 1. It takes the biggest score away first, so huge scores
    do not overflow.

    Args:
        scores: any numbers

    Returns:
        the shares

    Example:
        ```python
        from machine.parts.maths import softmax
        [round(s, 3) for s in softmax([2.0, 1.0, 0.0])]    # → [0.665, 0.245, 0.09]
        softmax([1000.0, 1000.0])         # → [0.5, 0.5]
        ```
    """
    m = max(scores)                         # taking away the biggest changes no share
    e = [math.exp(s - m) for s in scores]
    t = sum(e)
    return [x / t for x in e]

def biggest(values: Sequence[float]) -> int:                        # the place of the biggest number
    """The place of the biggest number.

    Args:
        values: a list of numbers

    Returns:
        a place, counting from 0

    Example:
        ```python
        from machine.parts.maths import biggest
        biggest([4, 8, 1])                # → 1
        ```
    """
    return values.index(max(values))
