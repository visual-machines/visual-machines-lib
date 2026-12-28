# Which cards are alike: card_distance and closest_cards.
import unittest
from machine import *


class Alike(unittest.TestCase):
    def test_closest_first_and_every_pair_once(self):
        m = Machine(Kinds.JOINED, letters=COURSE_LETTERS)
        pairs = m.closest_cards()
        self.assertEqual(len(pairs), 276)
        self.assertEqual([d for _, _, d in pairs], sorted(d for _, _, d in pairs))
        a, b, d = pairs[0]
        self.assertEqual(m.card_distance(a, b), d)
        self.assertEqual(m.card_distance(a, a), 0.0)
        self.assertEqual(m.closest_cards(2, card="answer")[0][2], m.card_distance(*m.closest_cards(1, "answer")[0][:2], card="answer"))

    def test_clear_messages(self):
        m = Machine(Kinds.JOINED, letters=COURSE_LETTERS)
        for wrong in (lambda: m.card_distance("a", "c", "both"), lambda: m.closest_cards(-1),
                      lambda: Machine(Kinds.COUNTING, letters="ab").closest_cards()):
            with self.assertRaises(MachineError):
                wrong()


if __name__ == "__main__":
    unittest.main()
