# Saving and loading

Training takes time, so save a machine and load it later. You load into a machine you made, with `machine.load(...)`; `load(...)` on its own makes the machine and loads it in one line. A plain name such as `"mine"` saves into a folder called `saved` where you are. A path ending in `.json` saves exactly there.

## The short way

```python
from machine import *
machine = Machine()
machine.train("the cat sat. the dog ran.", rounds=5, show=False)
machine.save("mine")              # → PosixPath('saved/mine.json')
again = Machine()
again.load("mine")
# → <average machine: lookback=4, numbers_per_card=2, cards_per_letter=1, step=0.5 | 26 numbers | trained>
```

It goes in a folder called `saved`, next to where you run your program.

## Ready-made machines

```python
for model in Models:
    print(model)
# → sankofa-8
# → sankofa-8-untrained
# → no-order-8
# → one-card-2
# → sankofa-transformer
# → sankofa-answers
# → worksheet-one-card
# → worksheet-two-cards
```

`Models.SANKOFA_8` is the one to start with. `Models.SANKOFA_8_UNTRAINED` is the same machine before it learned anything, so you can train it yourself and compare.

## The catch

A saved machine only knows the letters and the text it was trained on. Training it again on new text moves its numbers, so it can get worse at the old text. Save under a new name if you want to keep the old one.

## What we did

We saved a machine, loaded it again, and listed the ready-made ones.

Next: [inside one guess](07-inside.md).

## A path of your own

```python
import tempfile
from machine import *
folder = tempfile.mkdtemp()
machine = Machine()
machine.train("the cat sat. " * 5, rounds=20, show=False)
path = machine.save(folder + "/mine.json")
again = Machine()
again.load(folder + "/mine.json")
# → <average machine: lookback=4, numbers_per_card=2, cards_per_letter=1, step=0.5 | 16 numbers | trained>
again.guess("the ") == machine.guess("the ")    # → True
```
