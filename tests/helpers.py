# What the test files share: the two texts, and a short way to train a card machine.
from machine import Machine, COURSE_LETTERS, read_text

data, big = read_text("data.txt"), read_text("big.txt")

def quiet(kind="average", **settings):
    """A machine that does not print "not trained yet"."""
    m = Machine(kind, **{"letters": COURSE_LETTERS, **settings})
    m._warned = True
    return m

def trained(rounds, kind="average", **settings):
    """Train on the small file. Gives back the machine, the loss and how many it gets right."""
    m = quiet(kind, **settings)
    q = m.generate_questions(data)
    m.train(data, rounds=rounds, show=False)
    return m, "%.3f" % m.average_loss(q), m.count_right(q)
