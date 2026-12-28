# Guessing and writing

## The shares behind a guess

```python
from machine import *
machine = Machine()
machine.load(Models.SANKOFA_8)
# → <joined machine: lookback=4, numbers_per_card=8, cards_per_letter=2, step=1.5 | 960 numbers | trained>
shares = machine.shares("the ")
for letter in sorted(shares, key=shares.get, reverse=True)[:4]:
    print(letter, round(100 * shares[letter]), "%")
# → c 29 %
# → d 24 %
# → m 17 %
# → b 16 %
```

`guess` always takes the biggest share.

## Writing

```python
machine.write("the ", 40)         # → 'the cat is small. the cat is small. the cat '
```

Always taking the biggest share often goes round in circles.

## Temperature

The **temperature** says how willing the machine is to take a less likely letter. A low one stays close to the likeliest letter, and a high one takes more risks.

```python
machine.write("the ", 40, temperature=0.5)    # → 'the cat is soft and the ball to the dog ran '
machine.write("the ", 40, temperature=1.5)    # → 'the little cat and thated ritthe dog ao the '
```

## Seed

Picking by chance needs dice. The **seed** says which dice rolls you get, so the same seed gives the same text, and your run matches someone else's.

```python
machine.write("the ", 40, temperature=1.5, seed=2)
# → 'the freeddo ball onyed gheppryend the\nmall. '
machine.write("the ", 40, temperature=1.5, seed=2)
# → 'the freeddo ball onyed gheppryend the\nmall. '
machine.write("the ", 40, temperature=1.5, seed=3)
# → 'the cat ia bal. the mat.\nthe ere.fthendrg an'
```

## Keep the work

A machine that looks back makes a label and a content for every letter. With `keep=True` it keeps them, and reads only the new letter. The text is the same, with less work. This store is called a KV cache.

```python
looker = Machine.load(Models.SANKOFA_TRANSFORMER)
looker.write("t", 7)    # → 'the old '
looker.multiplications    # → [6080, 11840, 17664, 23552, 29504, 35520, 41600]
looker.write("t", 7, keep=True)    # → 'the old '
looker.multiplications    # → [6080, 6144, 6208, 6272, 6336, 6400, 6464]
```

A text longer than `lookback` moves every letter to a new place, so from there the machine reads all of it again.

## The catch

The seed does nothing without a temperature, because then nothing is picked by chance. And good looking text does not mean the machine understands it: it only learned which letters follow which.

## What we did

We looked at the shares, wrote text, and used temperature and seed to change how it writes.

Next: [saving and loading](06-saving.md).
