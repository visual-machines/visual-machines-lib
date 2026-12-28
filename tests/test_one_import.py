# "import machine" must be enough for everything simple.
import unittest
import machine


class OneImport(unittest.TestCase):
    def test_simple_things_are_on_machine(self):
        for name in machine.__all__:
            self.assertTrue(hasattr(machine, name), name)

    def test_load_and_make(self):
        self.assertEqual(machine.load(machine.Models.SANKOFA_8).guess("the "), "c")
        self.assertEqual(machine.Machine(machine.Kinds.JOINED).kind, "joined")

    def test_your_variable_may_be_called_machine(self):
        scope = {}
        exec("""
import machine
machine = machine.Machine()
again = machine.Machine(machine.Kinds.JOINED)      # "machine" is now your own machine
sankofa = machine.load(machine.Models.SANKOFA_8)
""", scope)
        self.assertEqual(scope["again"].kind, "joined")
        self.assertEqual(scope["sankofa"].guess("the "), "c")
        import machine as library
        for name in library.__all__:
            self.assertTrue(hasattr(scope["machine"], name), name)

    def test_star_import_leaves_the_name_machine_free(self):
        scope = {}
        exec("from machine import *", scope)
        self.assertNotIn("machine", scope)
        exec("""
machine = Machine()
again = Machine(Kinds.JOINED)
sankofa = load(Models.SANKOFA_8)
""", scope)
        self.assertEqual(scope["sankofa"].guess("the "), "c")
