# The five kinds of machine

Every machine answers the same question, "which letter comes next?", but each kind works it out in a different way. You choose one from the `Kinds` list. If you choose nothing, you get the average machine.

| Kind | How it works | Think of it as |
|---|---|---|
| `COUNTING` | counts which letter came after each clue | keeping a tally on paper |
| `AVERAGE` | gives every letter a card of numbers, and averages the clue's cards | mixing paints: the order you added them is gone |
| `JOINED` | puts the clue's cards end to end | placing tiles in a row: order is kept |
| `ATTENTION` | each letter chooses how much to take from the letters before it | asking the people before you, and listening more to some |
| `TRANSFORMER` | attention and a little thinking, stacked in blocks | the same asking, done in several rounds |

```python
from machine import *
for kind in Kinds:
    print(Machine(kind, letters=COURSE_LETTERS))
# → <counting machine: lookback=1 | 0 counts | not trained yet>
# → <average machine: lookback=4, numbers_per_card=2, cards_per_letter=1, step=0.5 | 48 numbers | not trained yet>
# → <joined machine: lookback=4, numbers_per_card=8, cards_per_letter=2, step=1.5 | 960 numbers | not trained yet>
# → <attention machine: lookback=8, numbers_per_card=16, heads=4, blocks=1, step=0.01 | 1664 numbers | not trained yet>
# → <transformer machine: lookback=8, numbers_per_card=16, heads=4, blocks=2, step=0.01 | 6688 numbers | not trained yet>
```

## The order of letters

The average machine cannot tell `"eht "` from `"the "`, because it averages the cards. The joined machine can.

```python
average = Machine(Kinds.AVERAGE, letters=COURSE_LETTERS)
joined = Machine(Kinds.JOINED, letters=COURSE_LETTERS)
[round(x, 3) for x in average.make_pool(average.pick_up_cards("the "))]
# → [0.272, -0.494]
[round(x, 3) for x in average.make_pool(average.pick_up_cards("eht "))]    # → [0.272, -0.494]
joined.make_pool(joined.pick_up_cards("the ")) == joined.make_pool(joined.pick_up_cards("eht "))
# → False
```

## Settings

`lookback` is how many letters the machine reads to make one guess. `numbers_per_card` is how long each card is.

```python
Machine(Kinds.JOINED, lookback=6, numbers_per_card=4, letters=COURSE_LETTERS)
# → <joined machine: lookback=6, numbers_per_card=4, cards_per_letter=2, step=1.5 | 672 numbers | not trained yet>
```

A counting machine that looks back 4 letters cannot guess after a clue it never read. With `shorter_clues=True` it drops letters from the front of the clue until it finds one it has read.

```python
strict = Machine(Kinds.COUNTING, lookback=4)
helped = Machine(Kinds.COUNTING, lookback=4, shorter_clues=True)
strict.train("the cat sat.")
helped.train("the cat sat.")
helped.guess("at c")              # → 'a'
strict.guess("at c")              # → error: I have never seen this clue...
```

## Hidden layers and bias

The joined and average machines take two more settings. Both are off unless you ask for them.

```python
plain = Machine(Kinds.JOINED, letters=COURSE_LETTERS)
layered = Machine(Kinds.JOINED, layers=1, letters=COURSE_LETTERS)
biased = Machine(Kinds.JOINED, bias=True, letters=COURSE_LETTERS)
print(layered)
# → <joined machine: lookback=4, numbers_per_card=8, cards_per_letter=2, step=1.5, layers=1 | 1984 numbers | not trained yet>
```

A **hidden layer** sits between the pool and the answer cards. It is a pile of cards that belong to no letter. Each of them scores the pool, a score below 0 becomes 0, and the scores that come out are what the answer cards read. The layer has as many cards as the pool has numbers, so there is no size to choose. With more than one layer the usual step is divided by how many there are, because deep machines go wrong with big steps.

A **bias** is one extra learned number for each letter, added to its score whatever the clue is. It starts at 0.

    score = (letter's card × the numbers that came out of the last layer, added up) + the letter's bias

The blame reaches these numbers too, and `train`, `save` and `load` take care of them.

```python
text = read_text("data.txt")
questions = plain.generate_questions(text)
for machine in (plain, layered, biased):
    machine.train(text, rounds=100, show=False)
    print(machine.count_right(questions), "of", len(questions))
# → 307 of 405
# → 353 of 405
# → 304 of 405
```

The layer learns the text in fewer rounds. That is not the same as knowing more about new text: trained on the first 300 letters of `data.txt` for 100 rounds, with 8 different seeds, the machine with a layer got 58.5% of the rest right and the one without got 58.3%. The bias made next to no difference.

## The catch

A stronger kind is not always the better choice. The transformer takes far longer to train, and on a very small text it can learn the text by heart without learning anything useful about new text.

## What we did

We met the five kinds, saw that only some of them keep the order of letters, changed the settings, and added a hidden layer and a bias.

Next: [reading text](03-reading-text.md).
