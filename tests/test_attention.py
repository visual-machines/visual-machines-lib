# The attention and transformer machines: settings and mistakes. (Their training is in test_slow.py.)
import unittest
from machine import COURSE_LETTERS, Machine, MachineError
from helpers import big

class Attention(unittest.TestCase):
    def test_sizes(self):
        self.assertEqual(Machine("attention", letters=COURSE_LETTERS).brain.size(), 1664)
        self.assertEqual(Machine("transformer", letters=COURSE_LETTERS).brain.size(), 6688)

    def test_rounds_is_the_wrong_word(self):
        with self.assertRaisesRegex(MachineError, "has no rounds"):
            Machine("attention").train(big, rounds=3)

    def test_heads_must_share_equally(self):
        with self.assertRaisesRegex(MachineError, "cannot be shared equally by 3 heads"):
            Machine("attention", heads=3)

    def test_ready_made_transformer_writes(self):
        self.assertTrue(Machine.load("sankofa-transformer").write("the ", 20).startswith("the old dog"))
