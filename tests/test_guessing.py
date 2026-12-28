# Mistakes a reader can make when asking for a guess.
import unittest
from machine import Machine, MachineError
from helpers import quiet

class Guessing(unittest.TestCase):
    def test_unknown_letter(self):
        with self.assertRaisesRegex(MachineError, "I have no card for 'T'"):
            quiet().guess("The ")

    def test_empty_clue(self):
        with self.assertRaisesRegex(MachineError, "at least one letter"):
            quiet().guess("")

    def test_unknown_kind(self):
        with self.assertRaisesRegex(MachineError, "Choose one of"):
            Machine("atention")
