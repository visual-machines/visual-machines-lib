# load fills the machine you made, or makes one when there is none.
import unittest
from machine import Machine, Kinds, Models, MachineError, load


class Loading(unittest.TestCase):
    def test_fills_the_machine_you_made(self):
        machine = Machine()
        self.assertIs(machine.load(Models.SANKOFA_8), machine)
        self.assertEqual((machine.kind, machine.guess("the ")), ("joined", "c"))
        self.assertIs(machine.brain.m, machine)

    def test_every_model_into_a_plain_machine(self):
        for model in Models:
            machine = Machine()
            machine.load(model)
            self.assertEqual(repr(machine), repr(Machine.load(model)))

    def test_one_line_forms_make_a_new_one(self):
        self.assertIsNot(load(Models.SANKOFA_8), load(Models.SANKOFA_8))
        self.assertEqual(Machine.load(Models.SANKOFA_8).guess("the "), "c")

    def test_it_can_learn_after_loading(self):
        machine = Machine()
        machine.load(Models.SANKOFA_8)
        machine.train("a zebra sat. " * 3, rounds=2, show=False)
        self.assertIn("z", machine.letters)

    def test_a_matching_choice_is_fine_and_a_clash_is_not(self):
        Machine(Kinds.JOINED, lookback=4).load(Models.SANKOFA_8)
        for made in (Machine(Kinds.TRANSFORMER), Machine(lookback=6)):
            with self.assertRaisesRegex(MachineError, "You made a machine with"):
                made.load(Models.SANKOFA_8)

    def test_no_name_lists_the_models(self):
        for call in (lambda: Machine().load(), lambda: Machine.load(), lambda: load()):
            with self.assertRaisesRegex(MachineError, "sankofa-8"):
                call()

    def test_a_refused_load_changes_nothing(self):
        for kind, model in ((Kinds.TRANSFORMER, Models.SANKOFA_8), (Kinds.AVERAGE, Models.SANKOFA_TRANSFORMER)):
            machine = Machine(kind)
            before = (repr(machine), list(machine.letters), repr(machine.brain.state()))
            with self.assertRaisesRegex(MachineError, "You made a machine with kind"):
                machine.load(model)
            self.assertEqual((repr(machine), list(machine.letters), repr(machine.brain.state())), before)

    def test_mix_ups_say_what_to_do(self):
        for words, call in (("is a kind of machine", lambda: Machine().load(Kinds.AVERAGE)),
                            ("is a saved machine, not a kind", lambda: Machine(Models.SANKOFA_8)),
                            ("load needs the name", lambda: Machine().load(Machine()))):
            with self.assertRaisesRegex(MachineError, words):
                call()

    def test_load_takes_models_never_kinds(self):
        for kind in Kinds:
            for name in (kind, str(kind)):
                with self.assertRaisesRegex(MachineError, "is a kind of machine"):
                    Machine().load(name)
            with self.assertRaisesRegex(MachineError, "name of a kind"):
                Machine().save(str(kind))
        self.assertFalse({str(m) for m in Models} & {str(k) for k in Kinds})
