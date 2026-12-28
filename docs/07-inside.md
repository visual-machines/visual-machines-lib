# Inside one guess

Nothing here is hidden. A card machine makes one guess in four steps, and you can call each one.

```python
from machine import *
machine = Machine(Kinds.AVERAGE, letters=COURSE_LETTERS)
```

## 1. Pick up the cards of the clue

```python
cards = machine.pick_up_cards("the ")
for card in cards:
    print([round(x, 3) for x in card])
# → [-0.45, -0.554]
# → [0.473, 0.353]
# → [0.784, -0.826]
# → [0.279, -0.95]
```

## 2. Make the pool

    pool = (card 1 + card 2 + card 3 + card 4) / 4, number by number

```python
pool = machine.make_pool(machine.pick_up_cards("the "))
[round(x, 3) for x in pool]       # → [0.272, -0.494]
round((cards[0][0] + cards[1][0] + cards[2][0] + cards[3][0]) / 4, 3)    # → 0.272
```

## 3. Score every letter

A score says how much a letter's card points the same way as the pool:

    score = (card number 1 × pool number 1) + (card number 2 × pool number 2)

```python
scores = machine.score_all(pool)
c = machine.pick_up_cards("c")[0]
round(c[0] * pool[0] + c[1] * pool[1], 3)    # → 0.422
round(scores[machine.letters.index("c")], 3)    # → 0.422
```

## 4. Turn the scores into shares

    share = e^score / (e^score of every letter, all added together)

`e` is a fixed number, about 2.718. `e^score` is `e` multiplied by itself "score" times, which makes every value positive.

```python
import math
total = sum(math.exp(s) for s in scores)
round(math.exp(scores[machine.letters.index("c")]) / total, 4)    # → 0.0536
round(machine.shares("the ")["c"], 4)    # → 0.0536
```

## All the steps at once

`explain` prints the steps of one guess. With `all_letters=True` it prints every letter's score and share, not only the four biggest.

```python
small = load(Models.WORKSHEET_ONE_CARD)
small.explain("the ", all_letters=True)
# → clue: 'the '
# →   card of 't': [-0.450, -0.554]
# →   card of 'h': [0.473, 0.353]
# →   card of 'e': [0.784, -0.826]
# →   card of ' ': [0.279, -0.950]
# → pool (the average of the cards): [0.272, -0.494]
# → every letter, its score and its share:
# →   't'    score     0.1513   share 0.1366
# →   'h'    score    -0.0462   share 0.1121
# →   'e'    score     0.6212   share 0.2185
# →   ' '    score     0.5451   share 0.2025
# →   'c'    score     0.4222   share 0.1791
# →   'd'    score     0.2537   share 0.1513
# → guess: 'e'
small.show_cards()
# →   't'     -0.450  -0.554
# →   'h'      0.473   0.353
# →   'e'      0.784  -0.826
# →   ' '      0.279  -0.950
# →   'c'     -0.156  -0.940
# →   'd'     -0.319  -0.689
```

## Then learn from the mistake

The **blame** says which way each number should move:

    new number = old number - step × blame

```python
before = machine.how_wrong("the ", "c")
blame = machine.find_blame("the ", "c")
[round(x, 3) for x in blame.of("t")]    # → [0.076, 0.123]
machine.change_cards(blame)
round(before, 3), round(machine.how_wrong("the ", "c"), 3)    # → (2.926, 2.732)
```

`blame.show()` prints the blame of every card. To check one blame by measuring, `try_change` adds a little to one number, sees how far the loss moves, and puts the number back. The answer should be close to blame × change.

```python
blame = machine.find_blame("the ", "c")
"%.4f" % (0.01 * blame.of("t")[0])    # → '0.0004'
"%.4f" % machine.try_change([("the ", "c")], "t", 1, 0.01)    # → '0.0004'
```

## The catch

One question is not training. Changing the cards to suit one question can make other questions worse, which is why `train` adds up the blame of all of them before it changes anything.

## What we did

We picked up the cards, made the pool, scored every letter, turned the scores into shares, and changed the numbers once so the loss went down.

Next: [every call in one place](08-reference.md).
