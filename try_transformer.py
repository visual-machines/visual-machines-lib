# Train a transformer yourself. This is the slow one: about a minute and a half on a computer.
from machine import *

big = read_text("big.txt")
practice, new = big[:16000], big[-4000:]        # keep some text away, to test on

machine = Machine(Kinds.TRANSFORMER)                # try Kinds.ATTENTION, or heads=1, or blocks=1
print(machine)
loss = machine.train(practice, changes=500)
questions = machine.generate_questions(new)
print("practice loss %.3f, right on new text %.1f of 100" % (loss, 100 * machine.count_right(questions) / len(questions)))
print(machine.write("the ", 60))
machine.save("my-transformer")                  # load it later with load("my-transformer")
