# The joined machine: the numbers of "Keep the order".
import unittest
from machine import Machine, MachineError
from helpers import data, quiet, trained

class Joined(unittest.TestCase):
    def test_400_rounds(self):
        m, loss, right = trained(400, "joined")
        self.assertEqual((loss, right), ("0.313", 358))
        shares = m.shares("the ")
        self.assertEqual(("%.1f" % (100 * shares["c"]), "%.1f" % (100 * shares["d"])), ("29.3", "23.8"))
        ready = Machine.load("sankofa-8")       # training gives the ready-made machine, to the last digit
        for mine, theirs in ((m.brain.cards, ready.brain.cards), (m.brain.answers, ready.brain.answers)):
            for row, other in zip(mine, theirs):        # to 6 places: Python before 3.12 adds up slightly differently
                for x, y in zip(row, other):
                    self.assertAlmostEqual(x, y, places=6)

    def test_step_too_large(self):
        with self.assertRaisesRegex(MachineError, "Try a smaller step"):
            quiet("joined", step=1e6).train(data, rounds=5, show=False)
