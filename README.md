# visual-machines

Small language models you can open up, for the course "LLM from scratch" (https://ebotwe.dev/writing).
Plain Python, no other libraries. Everything is reached from a `Machine`.

```python
from machine import *

machine = Machine(Kinds.AVERAGE, lookback=4, numbers_per_card=2)
text = machine.read_text("data.txt")          # or your own string
machine.train(text, rounds=100)
print(machine.guess("the "))

print(load("sankofa-8").write("the ", 60))     # a ready-made machine
```

A new machine takes its letters from your text. For the articles' exact numbers, pass the course's letters
(`COURSE_LETTERS`).

Kinds: `counting`, `average`, `joined`, `attention`, `transformer`.

Try it from this folder: `python3 try_me.py`. Install it: `pip install .`
Test it: `python3 -m unittest discover -s tests` (put `SLOW=1` in front to run the slow trainings too).
Each feature has its own file: `python3 -m unittest discover -s tests -p test_joined.py`.

Every public class, method and function says what it does when you hover on it, with an example.
The examples are run by the tests.

## Ready-made models

Type `Models.` in your editor to see them all, each with a description.

```python
from machine import *
machine = Machine()
machine.load(Models.SANKOFA_8)
```

## Temperature and seed

`temperature` says how willing the machine is to take a less likely letter. `seed` says which dice rolls
it gets, so the same seed gives the same text.

```python
machine.write("the ", 40)                               # always the likeliest letter
machine.write("the ", 40, temperature=1.5)              # picks by chance, the same text every run
machine.write("the ", 40, temperature=1.5, seed=2)      # other dice, other text
```

## Kinds of machine

Type `Kinds.` in your editor to see the five, each with a description.

```python
from machine import *
Machine()                      # an average machine, the default
Machine(Kinds.TRANSFORMER)
```

## Documentation

Start at [docs/README.md](docs/README.md).
