# visual-machines

Small language models you can open up, for the course "LLM from scratch" (https://ebotwe.dev/writing).
Plain Python, no other libraries. Everything is reached from a `Machine`.

```python
from machine import *

machine = Machine(Kinds.JOINED)
text = machine.read_text("data.txt")          # or your own string
machine.train(text, rounds=100)
print(machine.guess("the "))

print(load("sankofa-8").write("the ", 60))     # a ready-made machine
```

A new machine takes its letters from your text. For the articles' exact numbers, pass the course's letters
(`COURSE_LETTERS`).

Kinds: `counting`, `average`, `joined`, `attention`, `transformer`.

## Hidden layers and bias

The joined and average machines can have hidden layers and a bias. Both are off unless you ask.

```python
Machine(Kinds.JOINED, layers=1)          # one hidden layer between the pool and the answer cards
Machine(Kinds.JOINED, bias=True)         # one extra learned number for each letter, added to its score
```

## See inside a machine

```python
from machine import *
machine = load(Models.WORKSHEET_TWO_CARDS)          # six letters, two cards each
two = [("the ", "c"), ("he d", "t")]                # (clue, the letter that comes next)

machine.show_cards()                                # the numbers on every card
machine.explain("the ", all_letters=True)           # one guess: cards, pool, every score and share
machine.find_blame("the ", "c").show()              # which numbers are to blame
machine.try_change(two, "t", 1, 0.01)               # move one number, see the loss move, put it back
machine.train_on(two, until=10)                     # train until 10 rounds are done in total
machine.percent_right(two)                          # the mark out of 100
machine.show_shares("the ")                         # the likeliest next letters

table = Machine(Kinds.COUNTING, lookback=4, shorter_clues=True)     # cuts a clue it never read shorter
table.train(read_text("data.txt"))
print(table.guess("my c"))
```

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

## License

[MIT](LICENSE).

