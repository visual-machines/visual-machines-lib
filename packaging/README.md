# visual-machines

Tiny language models you can open up, made for learning. A language model reads text and guesses what comes
next. These are small enough that you can see every number behind a guess.

1. **Take the course:** [LLM from scratch](https://ebotwe.dev/writing/series/llm-from-scratch) explains every step.
2. **Follow along:** run the same steps on your computer with this library.
3. **See inside:** [Visual Machines](https://visualmachines.app) shows the numbers of a guess, in your browser.

```
pip install visual-machines
```

## Use a trained machine

```python
from machine import *

machine = load(Models.SANKOFA_8)
machine.guess("the ")          # 'c'
machine.write("the ", 30)      # guess, add it, guess again
```

## Train on your own text

```python
from machine import *

machine = Machine(Kinds.JOINED)
machine.train(read_text("data.txt"), rounds=100)    # or any text of yours
machine.save("mine")                                # later: load("mine")
```

## Letters, words or pictures

A machine reads whatever pieces you give it. Here each piece is a whole word:

```python
from machine import *

text = "the cat sat on the mat . the dog ran to the cat . " * 6
machine = Machine(Kinds.COUNTING, letters=text.split())
machine.train(text)
machine.guess("the cat sat on the ")    # 'cat'
```

A food icon such as 🍕 can be a piece too.

## See every step

```python
from machine import *

machine = load(Models.SANKOFA_8)
machine.explain("the ")                  # one guess, step by step
machine.show_shares("the ")              # how likely each next letter is
machine.find_blame("the ", "c").show()   # which numbers to change so that 'c' is more likely
```

You can also move one number and watch what happens (`try_change`), or follow the worksheets by hand
(`load(Models.WORKSHEET_ONE_CARD)`).

## Five kinds

| Kind | How it guesses |
|---|---|
| `Kinds.COUNTING` | counts what came next |
| `Kinds.AVERAGE` | gives each piece a row of numbers and averages the last few (the default) |
| `Kinds.JOINED` | puts those rows side by side, so the order counts |
| `Kinds.ATTENTION` | each piece chooses how much to take from itself and the pieces before it |
| `Kinds.TRANSFORMER` | does attention and then a small thinking step, 2 times unless you change it |

Hover on any call in your editor to read what it does. Python 3.9 or newer, no other libraries. MIT licence.
