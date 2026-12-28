import unittest

from machine import *


class Answers(unittest.TestCase):
    def test_ready_made_answering_machine(self):
        m = load(Models.SANKOFA_ANSWERS)
        clue = "ann cola tom curry sam salad . ann ?"
        self.assertEqual(m.guess(clue), "cola")
        self.assertEqual("%.3f" % m.shares(clue)["cola"], "0.999")


if __name__ == "__main__":
    unittest.main()
