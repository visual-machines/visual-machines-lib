# Getting started

A **machine** here is a small program that reads text and learns to guess the next letter. In this page you load one that has already learned, ask it for a letter, and then train your own.

## One line at the top

```text
Python       from machine import *
TypeScript   import { Machine, load, Models, Kinds } from 'machine'
```

That gives you `Machine`, `load`, `Kinds` and `Models` by name. In Python, `import machine` works too, and then you write `machine.Machine()`.

## Load a machine that has already learned

The library comes with trained machines. You pick one from the `Models` list, so you do not have to remember any names.

```python
>>> from machine import *
>>> sankofa = load(Models.SANKOFA_8)
>>> sankofa.guess("the ")
'c'
>>> sankofa.write("the ", 30, temperature=0.5)
'the cat is soft and the ball to th'

```

`guess` gives you one letter. `write` guesses again and again, and adds each letter to the end.

## Train your own

A new machine knows nothing. You give it text, and it learns from that text. `data.txt` comes with the library.

```python
>>> machine = Machine(Kinds.AVERAGE)
>>> text = machine.read_text("data.txt")
>>> questions = machine.generate_questions(text)
>>> len(questions)
405
>>> questions[:3]
[('the ', 'l'), ('he l', 'i'), ('e li', 't')]
>>> round(machine.average_loss(questions), 3)
(not trained yet, so this is a random guess)
3.109
>>> machine.train(text, rounds=100, show=False)
>>> round(machine.average_loss(questions), 3)
2.735

```

The **loss** says how wrong the machine is. It went down, so the machine learned something.

## The catch

A lower loss does not mean the machine is good. It only means it is less wrong than before, on this text. Check what it writes, and test it on text it has not read.

## What we did

We loaded a trained machine and asked it for letters, then we made a new machine, gave it text and watched its loss go down.

Next: [the five kinds of machine](02-kinds.md).
