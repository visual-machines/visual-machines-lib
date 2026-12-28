# What the second review found, and tests for fixes that had none.
import json, os, tempfile, unittest
from machine import Machine, Kinds, Models, MachineError, load, read_text


class SecondReview(unittest.TestCase):
    def setUp(self):                      # the files these tests save go in a folder of their own
        folder, here = tempfile.TemporaryDirectory(), os.getcwd()
        os.chdir(folder.name)
        self.addCleanup(folder.cleanup)
        self.addCleanup(os.chdir, here)

    def says(self, words, call):
        with self.assertRaisesRegex(MachineError, words):
            call()

    def test_old_files_still_load(self):
        for kind, extra in (("joined", {}), ("attention", {"seed": -1}), ("attention", {"blocks": 3}), ("transformer", {"seed": 2 ** 40})):
            m = Machine(kind, letters="abc ")
            m.train("abc cab " * 4, **({"rounds": 2} if kind == "joined" else {"changes": 1}), show=False)
            m.save("old.json")
            data = json.load(open("old.json"))
            data.update(extra, alphabet="abc a")          # older files could hold a letter twice
            table = data["clue"] if kind == "joined" else data["tables"][0]
            table.append(list(table[0]))
            for other in (data.get("answer"), None if kind == "joined" else data["tables"][2]):
                if other:
                    other.append(list(other[0]))
            data.pop("memory", None)
            json.dump(data, open("old.json", "w"))
            old = load("old.json")
            self.assertEqual(old.letters, list("abc a"))
            self.assertEqual(len(old.write("abc ", 5)), 9)

    def test_load_over_a_loaded_untrained_machine(self):
        m = Machine(Kinds.JOINED)
        m.train("abcabcabcabc", rounds=1, show=False)     # other letters than Sankofa
        m.save("abc.json")
        Machine().load(Models.SANKOFA_8_UNTRAINED).load("abc.json")
        self.says("your own letters", lambda: Machine(letters="ab").load(Models.SANKOFA_8))

    def test_short_clue_is_not_swallowed(self):
        m = Machine(Kinds.JOINED)
        m.train("abcabcabcabc", rounds=2, show=False)
        self.says("at least 4", lambda: m.write("a", 10))
        self.says("at least 4", lambda: m.count_right([("a", "b")]))

    def test_step_too_large_never_leaves_a_broken_machine(self):
        for step in (20, 100, 1000):
            m = Machine(Kinds.JOINED, step=step)
            try:
                m.train(read_text("data.txt"), rounds=3, show=False)
            except MachineError:
                pass
            if m.letters:
                m.guess("the ") if "t" in m.letters else None

    def test_answers_are_one_letter(self):
        m = load(Models.SANKOFA_8)
        before = list(m.letters)
        for call in (lambda: m.find_blame("the ", "ca"), lambda: m.train_on([("the ", "cQ")]),
                     lambda: m.add_up_blame([]), lambda: m.add_up_blame([("the ", "ca")])):
            with self.assertRaises(MachineError):
                call()
        self.assertEqual(m.letters, before)
        self.assertEqual(m.count_right([]), 0)
        self.assertEqual(m.count_right(zip(["the "], ["c"])), 1)

    def test_train_on_undoes_a_failure(self):
        m = load(Models.SANKOFA_8)
        before = repr(m.brain.state())
        m.step = 1e6
        before = repr(m.brain.state())
        with self.assertRaises(MachineError):
            m.train_on(m.generate_questions(read_text("data.txt")), rounds=3)
        self.assertEqual(repr(m.brain.state()), before)

    def test_reading_one_text_training_another(self):
        m = Machine()
        first = m.generate_questions("zebra zoo ")
        m.train("the cat sat. the dog ran.", rounds=1, show=False)
        m.average_loss(first)

    def test_counting_keeps_its_seed(self):
        m = Machine(Kinds.COUNTING, seed=9)
        m.train("abab")
        m.save("nine")
        self.assertEqual(load("nine").seed, 9)

    def test_greedy_writing_keeps_flag_halves_apart(self):
        m = Machine(Kinds.COUNTING)
        m.train("a b")
        m.letters += ["\U0001F1EC", "\U0001F1ED"]
        m.brain.table = {"a": {"\U0001F1EC": 1}, "\U0001F1EC": {"\U0001F1ED": 1}, "\U0001F1ED": {"a": 1}}
        self.assertEqual(m.write("a", 3), "a\U0001F1EC\U0001F1EDa")

    def test_adam_memory(self):
        m = Machine(Kinds.ATTENTION)
        m.train("the cat sat on the mat. " * 3, changes=3, show=False)
        m.save("adam")
        self.assertEqual(load("adam").brain.steps, 3)
        m.save("bare", memory=False)
        self.assertEqual(load("bare").brain.steps, 0)
        m.brain.cards.b[0][0] = 5.0
        m.brain.restore(m.brain.state())
        self.assertEqual(m.brain.cards.b[0][0], 0.0)

    def test_a_stopped_training_leaves_no_blame(self):
        def after(leftover):
            m = Machine(Kinds.ATTENTION, seed=3)
            m.train("the cat sat on the mat. " * 3, changes=1, show=False)
            m.brain.cards.b[0][0] = leftover
            m.train("the cat sat on the mat. " * 3, changes=1, show=False)
            return m.brain.state()
        self.assertEqual(after(0.0), after(999.0))

    def test_a_sentence_is_not_a_file_name(self):
        Machine().train("i saved my notes in a file called notes.txt", rounds=1, show=False)
        self.says("file name", lambda: Machine().train("my story.md"))
