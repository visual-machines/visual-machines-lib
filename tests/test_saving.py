# Save, load and carry on training.
import tempfile, unittest
from machine import Machine, MachineError
from helpers import data, big, quiet

class Saving(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = folder.name + "/half.json"

    def test_cards_carry_on(self):
        whole, half = quiet("joined"), quiet("joined")
        whole.train(data, rounds=40, show=False)
        half.train(data, rounds=20, show=False)
        half.save(self.path)
        half = Machine.load(self.path)
        half.train(data, rounds=20, show=False)
        self.assertEqual((whole.brain.cards, whole.brain.answers), (half.brain.cards, half.brain.answers))

    def test_attention_machines_carry_on(self):
        for kind in ("attention", "transformer"):
            whole, half = quiet(kind), quiet(kind)
            whole.train(big[:2000], changes=4, show=False)
            half.train(big[:2000], changes=2, show=False)
            half.save(self.path)
            half = Machine.load(self.path)
            half.train(big[:2000], changes=2, show=False)
            self.assertEqual([t.v for t in whole.brain.tables], [t.v for t in half.brain.tables])

    def test_counting(self):
        m = Machine("counting", lookback=3)
        m.train(data)
        m.save(self.path)
        self.assertEqual(Machine.load(self.path).write("the", 30), m.write("the", 30))

    def test_no_such_machine(self):
        with self.assertRaisesRegex(MachineError, "Ready-made ones"):
            Machine.load("nope")
