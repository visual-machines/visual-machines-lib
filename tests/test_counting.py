# The counting machine.
import unittest
from machine import Machine, MachineError
from helpers import data

class Counting(unittest.TestCase):
    def test_right_answers(self):
        for lookback, right, total in ((1, 213, 408), (4, 358, 405)):
            m = Machine("counting", lookback=lookback)
            m.train(data)
            q = m.generate_questions(data)
            self.assertEqual((m.count_right(q), len(q)), (right, total))

    def test_it_writes_in_circles(self):
        m = Machine("counting")
        m.train(data)
        self.assertEqual(m.write("t", 14), "the the the the"[:15])

    def test_a_clue_it_never_saw(self):
        m = Machine("counting", letters=" thecas.z")
        m.train("the cat sat.")
        with self.assertRaisesRegex(MachineError, "never seen this clue"):
            m.guess("z")

    def test_it_has_no_blame(self):
        with self.assertRaisesRegex(MachineError, "not on the counting machine"):
            Machine("counting").find_blame("t", "h")
