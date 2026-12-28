# One test for each thing the reviews found, so none of them comes back.
import unittest
from pathlib import Path
from machine import Machine, Kinds, Models, MachineError, load, read_text
from helpers import quiet


class Review(unittest.TestCase):
    def says(self, words, call):
        with self.assertRaisesRegex(MachineError, words):
            call()

    def test_a_loaded_transformer_is_not_harmed_by_more_training(self):
        m, big = load(Models.SANKOFA_TRANSFORMER), read_text("big.txt")
        new = m.generate_questions(big[-4000:])[:200]
        before = m.average_loss(new)
        m.train(big[:16000], changes=1, show=False)
        self.assertLess(m.average_loss(new), before + 0.15)

    def test_counting_with_digits_keeps_its_ties(self):
        m = Machine(Kinds.COUNTING)
        m.train("a2a1 b9b1 b9b1 ")
        m.save("digits")
        self.assertEqual((load("digits").guess("a"), load("digits").guess("b")), (m.guess("a"), m.guess("b")))
        self.assertEqual(m.brain.state()["order"]["a"], ["2", "1"])

    def test_ready_made_names_are_not_overwritten(self):
        self.says("ready-made machine", lambda: load(Models.SANKOFA_8).save("sankofa-8"))

    def test_nothing_to_save_before_any_text(self):
        self.says("no cards to save", lambda: Machine().save("empty"))

    def test_short_clue_without_a_space(self):
        m = Machine(Kinds.JOINED)
        m.train("abcabcabcabc", rounds=2, show=False)
        self.says("at least 4 letters", lambda: m.guess("a"))

    def test_temperature(self):
        m = load(Models.SANKOFA_8)
        for t in (1e-9, 0.001, 0.01, 100):
            self.assertEqual(len(m.write("the ", 12, temperature=t)), 16)
        self.says("0 or more", lambda: m.write("the ", temperature=-1))

    def test_own_seed_survives_saving(self):
        m = Machine(Kinds.JOINED, seed=5)
        m.train("abababab", rounds=2, show=False)
        m.save("five")
        self.assertEqual(Machine(Kinds.JOINED, seed=5).load("five").seed, 5)
        Machine(seed=9).load(Models.SANKOFA_8)          # an older file has no seed: no complaint

    def test_load_on_a_loaded_machine(self):
        self.assertEqual(Machine.load(Models.SANKOFA_8).load(Models.NO_ORDER_8).kind, "average")

    def test_failed_training_changes_nothing(self):
        for kind, text, how in ((Kinds.JOINED, "QZ", {}), (Kinds.JOINED, read_text("data.txt") + "QZ", {"rounds": 5})):
            m = quiet(kind, step=1e6) if how else load(Models.SANKOFA_8)
            m.generate_questions(read_text("data.txt"))
            before = (list(m.letters), repr(m.brain.state()))
            with self.assertRaises(MachineError):
                m.train(text, show=False, **how)
            self.assertEqual((list(m.letters), repr(m.brain.state())), before)

    def test_a_second_text_keeps_the_first(self):
        m = Machine()
        first = m.generate_questions("the cat sat.")
        m.generate_questions("a dog ran.")
        m.average_loss(first)

    def test_wrong_inputs_get_a_message(self):
        m = load(Models.SANKOFA_8)
        for call in (lambda: m.guess(5), lambda: m.average_loss("the cat"), lambda: m.average_loss([]),
                     lambda: m.count_right("the cat"), lambda: m.how_wrong("the ", "ca"),
                     lambda: Machine(lookback="4"), lambda: Machine(numbers_per_card=0), lambda: Machine(step=0),
                     lambda: Machine(seed=-1), lambda: Machine(cards_per_letter=3),
                     lambda: Machine(Kinds.ATTENTION, blocks=3), lambda: Machine(Kinds.COUNTING, step=1),
                     lambda: m.train("the cat sat.", rounds=-5), lambda: Machine().train("my story.md")):
            with self.assertRaises(MachineError):
                call()

    def test_small_things(self):
        self.assertEqual(Machine("Average").kind, "average")
        self.assertEqual(Machine(letters="aab").letters, ["a", "b"])
        m = load(Models.SANKOFA_8)
        m.save(Path("by-path.json"))
        self.assertEqual(load(Path("by-path.json")).guess("the "), "c")
        self.assertIn("Ask .of(letter)", repr(m.find_blame("the ", "c")))
        for name in ("by-path.json",):
            Path(name).unlink()
