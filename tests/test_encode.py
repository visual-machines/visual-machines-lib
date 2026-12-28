# encode turns text into IDs, and decode turns the IDs back.
import unittest
from machine import COURSE_LETTERS, Kinds, Machine, MachineError


class Encode(unittest.TestCase):
    def test_there_and_back(self):
        for kind in Kinds:
            machine = Machine(kind, letters=COURSE_LETTERS)
            ids = machine.encode("the cat sat.\n")
            self.assertEqual(ids[:3], [1, 2, 3])
            self.assertEqual(machine.decode(ids), "the cat sat.\n")

    def test_words(self):
        machine = Machine(letters=["ann", "had", "."])
        self.assertEqual(machine.encode("ann had ."), [0, 1, 2])
        self.assertEqual(machine.decode([0, 1, 2]), "ann had .")

    def test_lookup(self):
        machine = Machine(letters="abc")
        self.assertEqual(machine.lookup(), {"a": 0, "b": 1, "c": 2})
        self.assertEqual((machine.lookup("c"), machine.lookup(2), machine.lookup(0)), (2, "c", "a"))
        words = Machine(letters=["ann", "had"])
        self.assertEqual((words.lookup("had"), words.lookup(1)), (1, "had"))
        for wrong in ("z", "ab", "", 3, -1, 1.5):
            self.assertRaises(MachineError, machine.lookup, wrong)

    def test_spaces_round_a_word(self):
        machine = Machine(letters=["ann", "had"])
        for text in ("had ", " had", "had\n"):
            self.assertEqual(machine.lookup(text), 1)

    def test_decode_reads_ids_once(self):
        self.assertEqual(Machine(letters="abc").decode(map(int, "201")), "cab")

    def test_empty(self):
        machine = Machine(letters="abc")
        self.assertEqual((machine.encode(""), machine.decode([])), ([], ""))

    def test_clear_messages(self):
        machine = Machine(letters="abc")
        for call in (lambda: machine.encode("az"), lambda: machine.encode(5),
                     lambda: machine.decode([3]), lambda: machine.decode([-1])):
            self.assertRaises(MachineError, call)


if __name__ == "__main__":
    unittest.main()
