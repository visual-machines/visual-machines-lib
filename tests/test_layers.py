# Hidden layers and bias. With neither, a machine must be exactly what it was before they existed.
import contextlib, io, json, os, tempfile, unittest
from helpers import data, quiet
from machine import Machine, Kinds, MachineError, Models, load

EXTRAS = [("joined", {"layers": 1}), ("joined", {"bias": True}), ("joined", {"layers": 2, "bias": True}),
          ("average", {"layers": 1, "bias": True}),
          ("average", {"layers": 2, "bias": True, "cards_per_letter": 2, "numbers_per_card": 6})]
TWO = [("the ", "c"), ("he d", "t"), ("cat ", "s")]


def printed(run):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        run()
    return out.getvalue()


class Off(unittest.TestCase):
    def test_off_is_the_machine_from_before(self):
        for kind in ("joined", "average"):
            plain, off = quiet(kind), quiet(kind, layers=0, bias=False)
            for m in (plain, off):
                m.train(data, rounds=5, show=False)
            self.assertEqual(json.dumps(plain.brain.state()), json.dumps(off.brain.state()))
            self.assertEqual(repr(plain), repr(off))
            self.assertEqual(list(plain.brain.state()), ["context", "pooling", "step", "clue", "answer", "rounds", "seed"])

    def test_the_cards_start_the_same(self):
        plain = quiet("joined")
        for extra in ({"layers": 1}, {"bias": True}, {"layers": 3, "bias": True}):
            m = quiet("joined", **extra)
            self.assertEqual((m.brain.cards, m.brain.answers), (plain.brain.cards, plain.brain.answers))
        # a bias starts at 0, so before any training it changes nothing
        self.assertEqual(quiet("joined", bias=True).shares("the "), plain.shares("the "))


class BlameOfExtras(unittest.TestCase):
    def test_every_number_against_a_measured_nudge(self):
        for kind, settings in EXTRAS:
            m = quiet(kind, **{"numbers_per_card": 3, **settings})
            m.train(data, rounds=5, show=False)          # away from the start, where every bias is 0
            blame, nudge = m.add_up_blame(TWO), 1e-5
            rows = [(m.brain.cards[i], blame.of(ch)) for i, ch in enumerate(m.letters)]
            if m.cards_per_letter == 2:
                rows += [(m.brain.answers[i], blame.of_answer(ch)) for i, ch in enumerate(m.letters)]
            for n, layer in enumerate(m.brain.layers, 1):
                rows += list(zip(layer, blame.of_layer(n)))
            if m.bias:
                rows.append((m.brain.bias, [blame.of_bias(ch) for ch in m.letters]))
            checked = 0
            for numbers, said in rows:
                self.assertEqual(len(numbers), len(said))
                for d, old in enumerate(numbers):
                    numbers[d] = old + nudge
                    up = m.average_loss(TWO)
                    numbers[d] = old - nudge
                    down = m.average_loss(TWO)
                    numbers[d] = old
                    self.assertAlmostEqual((up - down) / (2 * nudge), said[d], delta=1e-6)
                    checked += 1
            self.assertEqual(checked, m.brain.size())    # no number was left out

    def test_try_change_on_a_bias(self):
        m = quiet("joined", layers=1, bias=True)
        self.assertAlmostEqual(m.try_change(TWO, "c", 1, 1e-5, card="bias") / 1e-5, m.add_up_blame(TWO).of_bias("c"), delta=1e-4)
        self.assertEqual(m.brain.bias, [0.0] * 24)

    def test_change_cards_moves_everything(self):
        m = quiet("joined", layers=2, bias=True)
        before, state = m.how_wrong("the ", "c"), json.loads(json.dumps(m.brain.state()))
        m.change_cards(m.find_blame("the ", "c"))
        self.assertLess(m.how_wrong("the ", "c"), before)
        for what in ("clue", "answer", "bias"):
            self.assertNotEqual(m.brain.state()[what], state[what])
        for layer, old in zip(m.brain.layers, state["layers"]):
            self.assertNotEqual(layer, old)

    def test_one_change_is_one_round(self):
        for kind, settings in EXTRAS:
            by_hand, trained = quiet(kind, **settings), quiet(kind, **settings)
            by_hand.change_cards(by_hand.add_up_blame(TWO))
            trained.train_on(TWO)
            self.assertEqual(by_hand.brain.state(), trained.brain.state())


class Using(unittest.TestCase):
    def test_it_learns_and_the_steps_agree(self):
        for kind, settings in EXTRAS:
            m = quiet(kind, **settings)
            questions = m.generate_questions(data)
            before = m.average_loss(questions)
            m.train(data, rounds=60, show=False)
            self.assertLess(m.average_loss(questions), before - 0.3)
            self.assertEqual(m.turn_into_shares(m.score_all(m.make_pool(m.pick_up_cards("the ")))), list(m.shares("the ").values()))
            self.assertEqual(len(m.write("the ", 20, temperature=0.8)), 24)

    def test_size(self):
        self.assertEqual([quiet("joined", **s).brain.size() for s in ({}, {"bias": True}, {"layers": 1}, {"layers": 2, "bias": True})],
                         [960, 984, 1984, 3032])

    def test_more_layers_take_smaller_steps(self):
        self.assertEqual([quiet("joined", layers=n).step for n in range(4)], [1.5, 1.5, 0.75, 0.5])
        self.assertEqual(quiet("joined", layers=3, step=1.0).step, 1.0)

    def test_printing(self):
        m = quiet("joined", layers=1, bias=True)
        self.assertIn("step=1.5, layers=1, bias=True | 2008 numbers", repr(m))
        for lines in (printed(lambda: m.explain("the ")), printed(lambda: m.explain("the ", all_letters=True))):
            self.assertIn("layer 1 (32 scores, ", lines)
            self.assertIn("bias   0.000", lines)
        for lines in (printed(m.show_cards), printed(m.find_blame("the ", "c").show)):
            self.assertEqual(len(lines.splitlines()), 48 + 1 + 32 + 1 + 24)
        self.assertNotIn("bias", printed(lambda: quiet("joined").explain("the ")))

    def test_new_letters_get_a_bias(self):
        m = Machine(Kinds.JOINED, layers=1, bias=True)
        m.train("the cat sat. ", rounds=2, show=False)
        old = list(m.brain.bias)
        m.add_letters("zoo")
        self.assertEqual((len(m.brain.bias), m.brain.bias[:len(old)]), (len(m.letters), old))
        m.train("a zoo cat. ", rounds=2, show=False)

    def test_a_failed_training_changes_nothing(self):
        m = quiet("joined", layers=2, bias=True, step=1e6)
        before = json.dumps(m.brain.state())
        with self.assertRaisesRegex(MachineError, "Try a smaller step"):
            m.train(data, rounds=5, show=False)
        self.assertEqual(json.dumps(m.brain.state()), before)

    def test_plain_messages(self):
        for kind in ("counting", "attention", "transformer"):
            for extra in ({"layers": 1}, {"bias": True}):
                with self.assertRaisesRegex(MachineError, "has no setting called %s. It works on the joined and average" % list(extra)[0]):
                    Machine(kind, **extra)
        for words, call in (("Use blocks=", lambda: Machine(Kinds.TRANSFORMER, layers=2)),
                            ("layers must be a whole number", lambda: Machine(Kinds.JOINED, layers=-1)),
                            ("layers must be a whole number", lambda: Machine(Kinds.JOINED, layers=True)),
                            ("bias is True or False", lambda: Machine(Kinds.JOINED, bias=1)),
                            ("has no bias", lambda: quiet().find_blame("the ", "c").of_bias("c")),
                            ("has no bias", lambda: quiet().try_change(TWO, "c", 1, 0.1, card="bias")),
                            ("no layer 1", lambda: quiet().find_blame("the ", "c").of_layer(1))):
            with self.assertRaisesRegex(MachineError, words):
                call()


class SavingExtras(unittest.TestCase):
    def setUp(self):
        folder, here = tempfile.TemporaryDirectory(), os.getcwd()
        os.chdir(folder.name)
        self.addCleanup(folder.cleanup)
        self.addCleanup(os.chdir, here)

    def test_carry_on(self):
        for kind, settings in EXTRAS:
            whole, half = quiet(kind, **settings), quiet(kind, **settings)
            whole.train(data, rounds=10, show=False)
            half.train(data, rounds=5, show=False)
            half.save("half.json")
            half = load("half.json")
            half.train(data, rounds=5, show=False)
            self.assertEqual(whole.brain.state(), half.brain.state())
            self.assertEqual(repr(Machine(kind, **settings).load("half.json")), repr(whole))

    def test_a_clash_says_so(self):
        for words, extra in (("layers 1, but .* has layers 0", {"layers": 1}), ("bias True, but .* has bias False", {"bias": True})):
            with self.assertRaisesRegex(MachineError, words):
                Machine(Kinds.JOINED, **extra).load(Models.SANKOFA_8)
        plain = Machine(Kinds.JOINED, layers=0, bias=False).load(Models.SANKOFA_8)
        self.assertEqual(plain.guess("the "), "c")
