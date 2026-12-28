# When something goes wrong

The library stops with a `MachineError` that says what to do. Here are the ones you are likely to meet.

## A misspelt kind

```python
>>> from machine import *
>>> Machine("transfomer")
Traceback (most recent call last):
    ...
machine.errors.MachineError: There is no "transfomer" machine. Choose one of: counting, average, joined, attention, transformer

```

Use the `Kinds` list and the editor will not let you misspell it.

## A file name where the text should be

```python
>>> Machine().train("story.txt")
Traceback (most recent call last):
    ...
machine.errors.MachineError: "story.txt" looks like a file name. Use read_text("story.txt") first.

```

Read the file first: `machine.train(machine.read_text("story.txt"))`.

## Too little text

```python
>>> Machine().train("hi")
Traceback (most recent call last):
    ...
machine.errors.MachineError: I need at least 5 letters: 4 for the clue, 1 for the answer.

```

## Asking before any text

```python
>>> Machine().guess("the ")
Traceback (most recent call last):
    ...
machine.errors.MachineError: I have not seen any text yet. Train me first, or give me letters=.

```

## The wrong word for training

```python
>>> Machine(Kinds.TRANSFORMER).train("the cat sat on the mat.", rounds=5)
Traceback (most recent call last):
    ...
machine.errors.MachineError: A transformer machine has no rounds. Use changes=: each change reads 32 pieces of the text.

```

## A model that does not exist

```python
>>> load("sankofa")
Traceback (most recent call last):
    ...
machine.errors.MachineError: There is no saved machine "sankofa". Ready-made ones: no-order-8, one-card-2, sankofa-8, sankofa-8-untrained, sankofa-transformer, worksheet-one-card, worksheet-two-cards

```

## What we did

We saw the common mistakes and how to put each one right.

Back to [the start](README.md).
