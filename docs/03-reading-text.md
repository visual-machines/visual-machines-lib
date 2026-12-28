# Reading text

A machine learns from **questions**. A question is a clue (a few letters) and the answer (the letter that came next). You do not have to cut the text yourself.

## Give it a string or a file

```python
>>> from machine import *
>>> machine = Machine()
>>> machine.generate_questions("the cat.")
[('the ', 'c'), ('he c', 'a'), ('e ca', 't'), (' cat', '.')]

```

Each clue has 4 letters, because this machine's `lookback` is 4. To read a file of your own, give `read_text` its path. It also reads `data.txt` and `big.txt`, which come with the library.

```python
>>> text = machine.read_text("data.txt")
>>> len(text)
409
>>> text[:30]
'the little cat sat on the mat.'

```

## Any letters

The machine takes its letters from your text: capitals, digits, other languages and emojis. A symbol you see counts as one letter.

```python
>>> fun = Machine(lookback=2)
>>> fun.generate_questions("🐱🐶🎉🐱")
[('🐱🐶', '🎉'), ('🐶🎉', '🐱')]
>>> "".join(fun.letters)
'🐱🐶🎉'

```

## The catch

A machine can only use letters it has seen. If you ask about a new one, it stops and says so.

```python
>>> fun.guess("ab")
Traceback (most recent call last):
    ...
machine.errors.MachineError: I have no card for 'a'. Train on text that has it. I know these letters: '🐱🐶🎉'

```

More letters also mean more cards, so training is slower with a very large alphabet.

## What we did

We turned text into questions, read a file, and used emojis as letters.

Next: [training](04-training.md).
