# Training

Training is how the machine gets less wrong. It asks every question, works out how much each number is to blame for the mistakes, and changes every number a little in the other direction. One pass over all the questions is a **round**.

## How wrong is one guess?

The machine gives every letter a **share**, and all the shares add up to 1. The loss looks only at the share of the right letter:

    loss = - ln(share of the right letter)

`ln` is the natural logarithm, a button on any scientific calculator. A share of 1 gives a loss of 0, and a smaller share gives a bigger loss.

```python
import math
from machine import *
machine = Machine(Kinds.AVERAGE, letters=COURSE_LETTERS)
share = machine.shares("the ")["c"]
round(share, 4)                   # → 0.0536
round(-math.log(share), 3)        # → 2.926
round(machine.how_wrong("the ", "c"), 3)    # → 2.926
```

## Train and measure

```python
text = machine.read_text("data.txt")
questions = machine.generate_questions(text)
machine.count_right(questions)    # → 26
machine.train(text, rounds=100)
# →   round    1 of 100: loss 3.162
# →   round   10 of 100: loss 3.087
# →   round   20 of 100: loss 2.971
# →   round   30 of 100: loss 2.882
# →   round   40 of 100: loss 2.832
# →   round   50 of 100: loss 2.800
# →   round   60 of 100: loss 2.778
# →   round   70 of 100: loss 2.763
# →   round   80 of 100: loss 2.752
# →   round   90 of 100: loss 2.744
# →   round  100 of 100: loss 2.738
machine.count_right(questions)    # → 84
round(machine.average_loss(questions), 3)    # → 2.737
```

## Rounds and changes

The counting machine counts once. The average and joined machines take `rounds`. The attention and transformer machines take `changes`: each change reads 32 short pieces of the text, not all of it.

```python
transformer = Machine(Kinds.TRANSFORMER, letters=COURSE_LETTERS)
loss = transformer.train(text, changes=3, show=False)
round(loss, 3)                    # → 3.088
```

## Stop along the way

`until` says how many rounds are to be done in total, so you can look at the machine after 1, 10 and 100 rounds without adding up the steps yourself. `percent_right` gives the mark out of 100.

```python
steps = Machine(Kinds.JOINED)
for rounds in (1, 10, 100):
    steps.train(text, until=rounds, show=False)
    print(rounds, "%.0f" % steps.percent_right(questions))
# → 1 14
# → 10 51
# → 100 74
```

## Questions you pick yourself

`train_on` learns from a list of questions that you choose, as on the worksheets. A counting machine can do this too: it counts each answer once.

```python
two = [("the ", "c"), ("he d", "t")]
worksheet = load(Models.WORKSHEET_ONE_CARD)
worksheet.train_on(two, until=2)
round(worksheet.average_loss(two), 3)    # → 1.527
table = Machine(Kinds.COUNTING, lookback=4)
table.train_on([("the ", "c"), ("the ", "c"), ("the ", "d")])
table.show_shares("the ", 2)
# → after 'the ': 'c' 66.7%, 'd' 33.3%
```

## The catch

Being right on the text it trained on can be memory, not learning. Keep some text away and test on that.

```python
fresh = Machine(Kinds.JOINED)
fresh.train(text[:300], show=False)
new = fresh.generate_questions(text[300:])
print(fresh.count_right(new), "of", len(new))    # → 60 of 105
```

## Questions you pick, on the machines that look back

`train_on` also works on the attention and transformer machines. A clue is guessed at its last place only.
With `rounds=`, every change reads every question and takes a plain step, `new = old - step x average blame`.
With `changes=`, every change picks 32 questions by chance and steps with Adam, as `train` does.
With `guess_from=`, you give texts, and every place from that one on guesses what comes next.

A list of whole words as `letters=` makes a word machine: clues are cut at the spaces.

```python
from machine import *
words = ["sam", "ann", "curry", "taco"]
machine = Machine(Kinds.ATTENTION, letters=words, lookback=5, step=0.5)
orders = [("sam curry ann taco ann", "taco"), ("sam curry ann taco sam", "curry")]
before = machine.average_loss(orders)
machine.train_on(orders, rounds=10)
machine.average_loss(orders) < before    # → True
machine.show_look("sam curry ann taco ann")
```

## Parts you can switch off

On both: `places=False` (no place cards), `mask=False` (later symbols are not hidden),
`divide=False` (look scores are not divided). On the transformer also: `think=False`,
`zero_rule=False` (numbers below 0 stay), `add=False`, `normalise=False`.

```python
from machine import *
machine = Machine(Kinds.TRANSFORMER, letters="abc", blocks=1, add=False, normalise=False)
machine.look("abc")["letters"]    # → ['a', 'b', 'c']
```

`uses=2` goes through the same blocks twice. The machine keeps the same count of numbers:

```python
once = Machine(Kinds.TRANSFORMER, letters="abc", blocks=1)
twice = Machine(Kinds.TRANSFORMER, letters="abc", blocks=1, uses=2)
once.brain.size() == twice.brain.size()    # → True
len(twice.look("abc", block=2)["shares"])    # → 3
```

## The blame of the grids

`find_blame`, `add_up_blame`, `change_cards` and `try_change` also work on the machines that look back.
`blame.grid("content")` is the blame of a whole grid, and `look_blame` shows the steps in between.

```python
from machine import *
machine = Machine(Kinds.ATTENTION, letters="abc", numbers_per_card=2, heads=1, places=False, step=0.5)
question = [("abc", "a")]
blame = machine.add_up_blame(question)
moved = machine.try_change(question, 1, 1, 0.0001, grid="content")      # row 1, number 1
abs(moved - 0.0001 * blame.grid("content")[0][0]) < 1e-8    # → True
list(machine.look_blame("abc", "a"))
# → ['letters', 'pools', 'pulls', 'averages', 'scores', 'asks', 'labels', 'contents']
before = machine.average_loss(question)
machine.change_cards(blame)
machine.average_loss(question) < before    # → True
```

## What we did

We measured how wrong one guess was, trained a machine, counted its right answers, and tested another one on text it had not read.

Next: [guessing and writing](05-writing.md).
