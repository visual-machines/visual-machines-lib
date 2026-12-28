# Words as symbols, train_on for the machines that look back, their switches, and look.
import io, os, subprocess, sys, tempfile, unittest
from contextlib import redirect_stdout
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


    def test_a_blank_clue_changes_nothing(self):
        for kind in ("average", "attention"):
            m = Machine(kind, letters=WORDS)
            before = m.brain.state()
            with self.assertRaises(MachineError):
                m.train_on([("  ", "taco")])
            with self.assertRaisesRegex(MachineError, "at least one word"):
                m.guess("  ")
            self.assertEqual(m.brain.state(), before)

    def test_a_word_has_no_space_in_it(self):
        for wrong in ("ann had", "", 3):
            with self.assertRaisesRegex(MachineError, "no space"):
                Machine(letters=["ann", wrong])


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


    def test_a_step_too_large_changes_nothing(self):
        stopped = 0
        for seed in range(12):          # some of these end with finite numbers that are too big to guess with
            m = small("transformer", {"normalise": False, "uses": 3}, step=30, seed=seed)
            before = m.brain.state()
            before = {**before, "tables": [[list(row) for row in t] for t in before["tables"]]}
            try:
                m.train_on(STORIES, rounds=2)
            except MachineError:
                stopped += 1
                self.assertEqual(m.brain.state()["tables"], before["tables"])
            self.assertTrue(all(0 <= s <= 1 for s in m.brain.shares(STORIES[0][0])))
            m.write("sam ann", 2, temperature=1)
        self.assertGreater(stopped, 0)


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


KINDS_THAT_LOOK = [("attention", {}), ("attention", {"places": False, "mask": False, "divide": False}), ("transformer", {}),
                   ("transformer", {"blocks": 1, "uses": 2}), ("transformer", {"think": False, "add": False}),
                   ("transformer", {"normalise": False, "zero_rule": False})]


def small(kind, extra, **more):
    m = Machine(kind, **{**dict(letters=WORDS, lookback=7, numbers_per_card=4, heads=2, step=0.5), **extra, **more})
    m._warned = True
    return m


class BlameOnGrids(unittest.TestCase):
    def test_every_blame_is_what_measuring_gives(self):
        for kind, extra in KINDS_THAT_LOOK:
            m = small(kind, extra)
            blame = m.add_up_blame(STORIES)
            for t, pile in zip(m.brain.tables, blame.tables):
                for row, blames in zip(t.v, pile):
                    for d in (0, 3):
                        old = row[d]
                        row[d] = old + 1e-5
                        up = m.average_loss(STORIES)
                        row[d] = old - 1e-5
                        down = m.average_loss(STORIES)
                        row[d] = old
                        self.assertAlmostEqual((up - down) / 2e-5, blames[d] / 3, places=6)

    def test_change_cards_is_one_round_of_train_on(self):
        for kind, extra in KINDS_THAT_LOOK:
            one, two = small(kind, extra), small(kind, extra)
            one.change_cards(one.add_up_blame(STORIES))
            two.train_on(STORIES, rounds=1)
            self.assertEqual(one.brain.state(), two.brain.state())

    def test_try_change_on_a_grid_and_on_cards(self):
        m = small("transformer", {})
        blame, before = m.add_up_blame(STORIES), m.brain.state()
        for name in ("ask", "label", "content"):
            moved = m.try_change(STORIES, 2, 3, 1e-5, grid=name, block=2)
            self.assertAlmostEqual(moved, 1e-5 * blame.grid(name, 2)[1][2], places=9)
        self.assertAlmostEqual(m.try_change(STORIES, "ann", 1, 1e-5), 1e-5 * blame.of("ann")[0], places=9)
        self.assertAlmostEqual(m.try_change(STORIES, "taco", 1, 1e-5, card="answer"), 1e-5 * blame.of_answer("taco")[0], places=9)
        self.assertEqual(m.brain.state(), before)

    def test_look_blame_gives_the_grids(self):
        for kind, extra in KINDS_THAT_LOOK[:2]:          # one look: a grid's blame is card number x result blame
            m = small(kind, extra)
            clue, answer = STORIES[0]
            blame = m.find_blame(clue, answer)
            x = m.brain.inputs(m.pick_up_cards(clue))
            for head in (1, 2):
                steps = m.look_blame(clue, answer, head=head)
                for name in ("ask", "label", "content"):
                    for a in range(4):
                        for d in range(2):
                            made = sum(word[a] * b[d] for word, b in zip(x, steps[name + "s"]))
                            self.assertAlmostEqual(made, blame.grid(name)[a][2 * (head - 1) + d], places=12)

    def test_mistakes(self):
        m = small("attention", {})
        blame = m.find_blame(*STORIES[0])
        for wrong in (lambda: blame.grid("name"), lambda: blame.grid("ask", 2), lambda: blame.of("pizza"),
                      lambda: blame.of_place(8), lambda: m.try_change(STORIES, 5, 1, 0.1, grid="ask"),
                      lambda: m.change_cards(Machine(letters="ab").find_blame("a", "b")),
                      lambda: Machine(letters="ab").change_cards(blame),
                      lambda: Machine(letters="ab").try_change([("a", "b")], 1, 1, 0.1, grid="ask"),
                      lambda: Machine(Kinds.COUNTING).find_blame("a", "b")):
            with self.assertRaises(MachineError):
                wrong()


class KeptWork(unittest.TestCase):
    def test_the_same_text_with_less_work(self):
        for kind, extra in KINDS_THAT_LOOK:
            if extra.get("mask") is False:
                extra = {**extra, "mask": True}
            m = small(kind, extra)
            for temperature in (None, 1.0):
                plain, much = m.write("sam ann", 9, temperature), m.multiplications
                kept, little = m.write("sam ann", 9, temperature, keep=True), m.multiplications
                self.assertEqual(plain, kept)
                self.assertEqual(len(much), 9)
                self.assertEqual(much[0], little[0])                # the first time everything is read
                self.assertTrue(all(b < a for a, b in zip(much[1:6], little[1:6])))
                self.assertEqual(much[6:], little[6:])              # past lookback all is read again

    def test_the_numbers_of_the_article(self):
        m = Machine(Kinds.TRANSFORMER, letters=COURSE_LETTERS)
        m._warned = True
        m.write("t", 7)
        self.assertEqual(m.multiplications, [6080, 11840, 17664, 23552, 29504, 35520, 41600])
        m.write("t", 7, keep=True)
        self.assertEqual(m.multiplications, [6080, 6144, 6208, 6272, 6336, 6400, 6464])
        self.assertEqual(m.kept, 7 * 2 * 2 * 16)

    def test_what_cannot_keep(self):
        with self.assertRaisesRegex(MachineError, "mask=False"):
            Machine("attention", letters="abc", mask=False).write("a", 1, keep=True)
        with self.assertRaisesRegex(MachineError, "nothing to keep"):
            Machine(letters="abc").write("a", 1, keep=True)


class SameBlockTwice(unittest.TestCase):
    def test_size_and_way_through(self):
        once, twice = small("transformer", {"blocks": 1}), small("transformer", {"blocks": 1, "uses": 2})
        self.assertEqual(once.brain.size(), twice.brain.size())
        self.assertEqual(once.brain.state()["tables"], twice.brain.state()["tables"])
        self.assertNotIn("uses", repr(once) + str(once.brain.state()))
        self.assertIn("uses=2", repr(twice))
        two = small("transformer", {"blocks": 2})               # two blocks with the same numbers do the same
        block = twice.brain.stack[0]
        two.brain.stack = [block, block]
        two.brain.order = two.brain.stack
        for mine, other in zip((two.brain.cards, two.brain.places, two.brain.answers), twice.brain.tables):
            mine.v = other.v
        self.assertEqual(two.brain.scores("sam ann"), twice.brain.scores("sam ann"))
        self.assertNotEqual(once.brain.scores("sam ann"), twice.brain.scores("sam ann"))
        self.assertEqual(len(twice.look("sam ann", block=2)["shares"]), 2)
        with self.assertRaisesRegex(MachineError, "used 2 times"):
            twice.look("sam ann", block=3)

    def test_save_load_and_mistakes(self):
        m = small("transformer", {"blocks": 1, "uses": 2})
        m.train_on(STORIES, changes=2)
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "u.json")
            m.save(path)
            again = load(path)
        self.assertEqual(again.uses, 2)
        self.assertEqual(again.brain.scores("sam ann"), m.brain.scores("sam ann"))
        for kind, uses in (("attention", 2), ("average", 1), ("transformer", 0)):
            with self.assertRaises(MachineError):
                Machine(kind, letters="abc", uses=uses)

    def test_show_prints(self):
        out = io.StringIO()
        with redirect_stdout(out):
            small("transformer", {"blocks": 1, "uses": 2}).find_blame(*STORIES[0]).show()
        self.assertEqual(out.getvalue().count("grid"), 3)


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
