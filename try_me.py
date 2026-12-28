# Try the library. Run it from this folder:   python3 try_me.py
# It takes a few seconds. Change anything, and run it again.
from machine import *

print("1. A ready-made machine, with no training")
sankofa = load(Models.SANKOFA_8)
print(sankofa)
print("guess after 'the ':", sankofa.guess("the "))
print(sankofa.explain("the "))
print("it writes:", sankofa.write("the ", 60, temperature=0.5))

print("\n1b. Temperature and seed: change the numbers and run again")
print("none:             ", sankofa.write("the ", 40))                                 # always the likeliest letter
print("temperature 0.5:  ", sankofa.write("the ", 40, temperature=0.5))                # a little adventurous
print("temperature 1.5:  ", sankofa.write("the ", 40, temperature=1.5))                # very adventurous
print("1.5 again:        ", sankofa.write("the ", 40, temperature=1.5))                # same seed (7), same text
print("1.5, seed 2:      ", sankofa.write("the ", 40, temperature=1.5, seed=2))        # other dice, other text

print("\n2. Inside one guess")
sankofa.explain("the ")

print("\n3. Train your own")
machine = Machine(Kinds.AVERAGE, lookback=4, numbers_per_card=2)
text = machine.read_text("data.txt")            # or: text = "the cat sat. the dog ran."
questions = machine.generate_questions(text)
print(len(questions), "questions. The first three:", questions[:3])
print("loss before: %.3f" % machine.average_loss(questions))
machine.train(text, rounds=100)
print("loss after:  %.3f, right %d of %d" % (machine.average_loss(questions), machine.count_right(questions), len(questions)))

print("\n4. The counting machine")
counting = Machine(Kinds.COUNTING)
counting.train(text)
print(counting.write("t", 30))

print("\n5. A ready-made transformer")
transformer = load(Models.TRANSFORMER)
print(transformer)
print(transformer.write("the ", 80, temperature=0.5))
