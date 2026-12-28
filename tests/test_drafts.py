# Words as symbols, train_on for the machines that look back, their switches, and look.
import os, subprocess, sys, tempfile, unittest
from machine import COURSE_LETTERS, Kinds, Machine, MachineError, load

WORDS = ["sam", "ann", "tom", "taco", "curry", "salad"]
STORIES = [("sam curry ann taco tom salad ann", "taco"), ("sam curry ann taco tom salad tom", "salad"),
           ("sam curry ann taco tom salad sam", "curry")]


class Words(unittest.TestCase):
    def test_a_clue_is_cut_at_the_spaces(self):
        for kind in Kinds:
            m = Machine(kind, letters=WORDS)
            m._warned = True
            self.assertEqual(m.letters, WORDS)
            m.check_clue("sam curry", guessing=False)
            with self.assertRaisesRegex(MachineError, "no card for 'pizza'"):
                m.check_clue("sam pizza")

    def test_average_machine_on_words(self):
        m = Machine(Kinds.AVERAGE, letters=WORDS, lookback=2)
        m.train_on([("ann taco", "curry")], rounds=50)
        self.assertEqual(m.guess("ann taco"), "curry")
        self.assertEqual(m.write("sam ann taco", 1), "sam ann taco curry")

    def test_counting_and_text(self):
        m = Machine(Kinds.COUNTING, letters=["ann", "had", "taco"], lookback=2)
        m.train("ann had taco ann had taco")
        self.assertEqual(m.guess("ann had"), "taco")

    def test_save_and_load(self):
        m = Machine(Kinds.ATTENTION, letters=WORDS)
        m.train_on(STORIES, rounds=2)
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "w.json")
            m.save(path)
            again = load(path)
        self.assertEqual(again.letters, WORDS)
        self.assertEqual(again.shares(STORIES[0][0]), m.shares(STORIES[0][0]))


class TrainOn(unittest.TestCase):
    def test_plain_step_is_old_minus_step_times_blame(self):
        def total(m):
            return sum(m.how_wrong(c, a) for c, a in STORIES) / len(STORIES)
        for kind, extra in (("attention", {}), ("transformer", {"blocks": 1})):
            m = Machine(kind, letters=WORDS, lookback=7, numbers_per_card=4, heads=2, step=0.5, **extra)
            m._warned = True
            row = m.brain.grids[0].v[1] if kind == "attention" else m.brain.stack[0].grids[0].v[1]
            old = row[2]
            row[2] = old + 1e-5
            up = total(m)
            row[2] = old - 1e-5
            down = total(m)
            row[2] = old
            m.train_on(STORIES, rounds=1)
            after = m.brain.grids[0].v[1] if kind == "attention" else m.brain.stack[0].grids[0].v[1]
            self.assertAlmostEqual(old - after[2], 0.5 * (up - down) / 2e-5, places=6)

    def test_guess_from_a_place(self):
        m = Machine(Kinds.ATTENTION, letters="abc", lookback=4)
        loss = m.train_on(["abcab"], changes=3, guess_from=3)
        self.assertGreater(loss, 0)
        with self.assertRaisesRegex(MachineError, "Each text needs"):
            m.train_on(["abc"], guess_from=3)

    def test_mistakes(self):
        m = Machine(Kinds.ATTENTION, letters="abc")
        with self.assertRaisesRegex(MachineError, "not both"):
            m.train_on([("ab", "c")], rounds=1, changes=1)
        with self.assertRaisesRegex(MachineError, "no changes"):
            Machine(Kinds.JOINED).train_on([("abcd", "c")], changes=1)


class Switches(unittest.TestCase):
    def test_off_switches_change_the_machine(self):
        plain = Machine(Kinds.TRANSFORMER, letters=COURSE_LETTERS, blocks=1, add=False, normalise=False)
        attention = Machine(Kinds.ATTENTION, letters=COURSE_LETTERS)
        no_think = Machine(Kinds.TRANSFORMER, letters=COURSE_LETTERS, blocks=1, add=False, normalise=False, think=False)
        self.assertEqual(plain.brain.size(), attention.brain.size() + 16 * 64 * 2)
        self.assertEqual(no_think.brain.shares("the "), attention.brain.shares("the "))
        self.assertIn("add=False", repr(plain))
        self.assertNotIn("False", repr(attention))

    def test_no_places_means_no_order_in_the_look(self):
        m = Machine(Kinds.ATTENTION, letters="abc", places=False, mask=False)
        m._warned = True
        one, two = m.brain.pool("abc"), m.brain.pool("bac")
        self.assertTrue(all(abs(x - y) < 1e-12 for x, y in zip(one, two)))

    def test_mask_and_divide(self):
        m = Machine(Kinds.ATTENTION, letters="abc", mask=False, numbers_per_card=4, heads=1)
        self.assertEqual([len(r) for r in m.look("abc")["shares"]], [3, 3, 3])
        n = Machine(Kinds.ATTENTION, letters="abc", divide=False, mask=False, numbers_per_card=4, heads=1)
        self.assertAlmostEqual(n.look("abc")["scores"][0][0], 2 * m.look("abc")["scores"][0][0])

    def test_wrong_kind(self):
        with self.assertRaisesRegex(MachineError, "no setting called think"):
            Machine(Kinds.ATTENTION, think=False)
        with self.assertRaisesRegex(MachineError, "no setting called mask"):
            Machine(Kinds.JOINED, mask=False)

    def test_saved_switches_come_back(self):
        m = Machine(Kinds.TRANSFORMER, letters="abc", blocks=1, zero_rule=False, normalise=False)
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "s.json")
            m.save(path)
            again = load(path)
        self.assertFalse(again.zero_rule)
        self.assertFalse(again.normalise)
        self.assertEqual(again.brain.scores("ab"), m.brain.scores("ab"))


class Look(unittest.TestCase):
    def test_last_shares_are_the_ones_explain_uses(self):
        m = Machine(Kinds.TRANSFORMER, letters="abc", numbers_per_card=4, heads=2)
        _, _, back = m.brain.forward(m.brain.ids("abc"))
        for block in (1, 2):
            for head in (1, 2):
                self.assertEqual(m.look("abc", block, head)["shares"], back.shares[block - 1][head - 1])
        with self.assertRaisesRegex(MachineError, "2 block"):
            m.look("abc", block=3)

class CardsCopy(unittest.TestCase):
    def test_the_three_machine_copy_can_still_be_made(self):
        here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        with tempfile.TemporaryDirectory() as folder:
            out, packed = os.path.join(folder, "copy"), os.path.join(folder, "copy.json")
            subprocess.run([sys.executable, os.path.join(here, "tools", "make_cards_only.py"), here, out, packed],
                           check=True, capture_output=True)
            run = 'from machine import *; m = Machine(letters=["ann", "had"], lookback=1); m.train_on([("ann", "had")], rounds=9); print(m.guess("ann"))'
            got = subprocess.run([sys.executable, "-c", run], cwd=out, capture_output=True, text=True, check=True)
            self.assertTrue(got.stdout.strip().endswith("had"), got.stdout)


if __name__ == "__main__":
    unittest.main()
