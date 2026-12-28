# The Kinds list and the kinds the library has must not drift apart.
import unittest
from machine import Machine, Kinds, MachineError
from machine.kinds import KINDS


class KindsList(unittest.TestCase):
    def test_same_as_the_library(self):
        self.assertEqual(tuple(k.value for k in Kinds), KINDS)

    def test_member_and_name_make_the_same_machine(self):
        for kind in Kinds:
            self.assertEqual(repr(Machine(kind, letters="abc")), repr(Machine(kind.value, letters="abc")))

    def test_average_is_the_default(self):
        self.assertEqual(Machine().kind, Kinds.AVERAGE)

    def test_a_typo_lists_the_choices(self):
        with self.assertRaisesRegex(MachineError, "transformer"):
            Machine("transfomer")
