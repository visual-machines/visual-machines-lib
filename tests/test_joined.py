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
        self.assertEqual((m.brain.cards, m.brain.answers), (ready.brain.cards, ready.brain.answers))

    def test_step_too_large(self):
        with self.assertRaisesRegex(MachineError, "Try a smaller step"):
            quiet("joined", step=1e6).train(data, rounds=5, show=False)
