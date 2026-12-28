# The calls that keep the course scripts short: show_cards, blame.show, explain(all_letters=True),
# try_change, percent_right, until=, train_on for counting, show_shares, shorter_clues.
import contextlib, io, os, tempfile, unittest
from helpers import quiet, data
from machine import Machine, MachineError, Kinds, Models, load

TWO = [("the ", "c"), ("he d", "t")]


def printed(run):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        run()
    return out.getvalue().splitlines()


class Printing(unittest.TestCase):
    def test_one_card_rows(self):
        lines = printed(load("worksheet-one-card").show_cards)
        self.assertEqual(len(lines), 6)
        self.assertEqual(lines[0].split(), ["'t'", "-0.450", "-0.554"])

    def test_two_cards_share_a_row(self):
        machine = load("worksheet-two-cards")
        lines = printed(machine.show_cards)
        self.assertEqual(len(lines), 6)
        self.assertEqual(lines[0].split()[:2], ["'t'", "clue"])
        self.assertEqual(lines[0].split()[4], "answer")
        self.assertEqual(float(lines[0].split()[5]), round(machine.answer_card("t")[0], 3))

    def test_joined_answer_card_goes_underneath(self):
        lines = printed(load(Models.SANKOFA_8).show_cards)
        self.assertEqual(len(lines), 48)
        self.assertEqual((len(lines[2].split()), len(lines[3].split())), (10, 33))

    def test_no_minus_zero(self):
        machine = load("worksheet-one-card")
        machine.pick_up_cards("t")[0][0] = -0.0001
        self.assertNotIn("-0.000", "\n".join(printed(machine.show_cards)))

    def test_blame_show_is_of_and_of_answer(self):
        machine = load("worksheet-two-cards")
        blame = machine.find_blame("the ", "c")
        words = printed(blame.show)[0].split()
        self.assertEqual([float(words[2]), float(words[5])], [round(blame.of("t")[0], 3), round(blame.of_answer("t")[0], 3)])

    def test_counting_has_no_cards(self):
        self.assertRaisesRegex(MachineError, "show_cards works on", Machine(Kinds.COUNTING).show_cards)

    def test_explain_all_letters(self):
        machine = load("worksheet-two-cards")
        lines = printed(lambda: machine.explain("the ", all_letters=True))
        rows = [line for line in lines if " score " in line and line.startswith("  '")]
        self.assertEqual(len(rows), 6)
        self.assertIn("%.4f" % machine.shares("the ")["t"], rows[0])

    def test_show_shares(self):
        machine = load(Models.SANKOFA_8)
        self.assertEqual(printed(lambda: machine.show_shares("the ", 2)), ["after 'the ': 'c' 29.3%, 'd' 23.8%"])
        self.assertEqual(printed(lambda: machine.show_shares("the "))[0].count("%"), 4)
        self.assertRaises(MachineError, machine.show_shares, "the ", 0)

    def test_the_untrained_note_is_printed_once(self):
        was = Machine._warned
        try:
            Machine._warned = False
            def guesses():
                for _ in range(2):
                    Machine(letters="abc").guess("a")
            self.assertEqual(printed(guesses), ["(not trained yet, so these numbers are random)"])
        finally:
            Machine._warned = was


class TryChange(unittest.TestCase):
    def test_it_measures_and_puts_the_number_back(self):
        for name, card in (("worksheet-one-card", "clue"), ("worksheet-two-cards", "answer")):
            machine = load(name)
            before = [list(c) for c in machine.brain.cards + machine.brain.answers]
            moved = machine.try_change(TWO, "t", 1, 0.01, card=card)
            self.assertEqual(before, machine.brain.cards + machine.brain.answers)
            blame = machine.add_up_blame(TWO)
            self.assertAlmostEqual(moved, 0.01 * (blame.of if card == "clue" else blame.of_answer)("t")[0], places=4)

    def test_it_puts_the_number_back_after_a_mistake(self):
        machine = load("worksheet-one-card")
        card = machine.pick_up_cards("t")[0]
        old = list(card)
        self.assertRaises(MachineError, machine.try_change, [("THE ", "c")], "t", 1, 0.01)
        self.assertRaises(OverflowError, machine.try_change, TWO, "t", 1, 10 ** 400)
        self.assertEqual(card, old)

    def test_mistakes(self):
        machine = load("worksheet-one-card")
        for args, words in (((TWO, "t", 0, 0.01), "number must be"), ((TWO, "t", 3, 0.01), "from 1 to 2"),
                            ((TWO, "z", 1, 0.01), "no card for 'z'"), ((TWO, "t", 1, "a"), "change must be"),
                            ((TWO, "t", 1, 0.01, "both"), 'card is "clue"'), (([], "t", 1, 0.01), "list of")):
            self.assertRaisesRegex(MachineError, words, machine.try_change, *args)


class Until(unittest.TestCase):
    def test_train_until_is_the_same_as_rounds(self):
        one, two = quiet(), quiet()
        one.train(data, rounds=5, show=False)
        for rounds in (0, 2, 2, 5):
            two.train(data, until=rounds, show=False)
        self.assertEqual(one.brain.cards, two.brain.cards)

    def test_train_on_until_counts_change_cards(self):
        one, two = load("worksheet-one-card"), load("worksheet-one-card")
        one.train_on(TWO, 3)
        two.change_cards(two.add_up_blame(TWO))
        two.train_on(TWO, until=3)
        self.assertEqual(one.brain.cards, two.brain.cards)

    def test_a_loaded_machine_starts_from_its_saved_count(self):
        machine = load(Models.SANKOFA_8)
        self.assertEqual(machine.brain.rounds_done, 400)
        self.assertRaisesRegex(MachineError, "done 400 rounds", machine.train, data, until=100)

    def test_mistakes(self):
        machine = quiet()
        self.assertRaisesRegex(MachineError, "not both", machine.train, data, rounds=1, until=2)
        self.assertRaisesRegex(MachineError, "not both", machine.train_on, TWO, 1, 2)
        self.assertRaisesRegex(MachineError, "until must be", machine.train, data, until=-1)
        self.assertRaisesRegex(MachineError, "no until", Machine(Kinds.COUNTING).train, data, until=1)


class CountingTables(unittest.TestCase):
    def test_train_on(self):
        table = Machine(Kinds.COUNTING, lookback=4)
        table.train_on([("-", "c"), ("-", "c"), ("-", "d")])
        self.assertEqual(table.brain.table, {"-": {"c": 2, "d": 1}})
        self.assertEqual("%.0f" % table.percent_right([("-", "c"), ("-", "c"), ("-", "d")]), "67")

    def test_train_on_reads_like_train(self):
        one, two = Machine(Kinds.COUNTING, lookback=4), Machine(Kinds.COUNTING, lookback=4)
        one.train(data)
        two.train_on(one.generate_questions(data))
        self.assertEqual(one.brain.table, two.brain.table)

    def test_train_on_keeps_only_what_it_can_look_up(self):
        table = Machine(Kinds.COUNTING, lookback=2)
        table.train_on([("the ", "c")])
        self.assertEqual(table.guess("the "), "c")

    def test_it_has_no_rounds(self):
        table = Machine(Kinds.COUNTING)
        self.assertRaisesRegex(MachineError, "no rounds", table.train_on, TWO, 2)
        self.assertRaisesRegex(MachineError, "no rounds", table.train_on, TWO, until=1)
        self.assertEqual(table.brain.table, {})

    def test_shorter_clues_is_four_tables_on_the_same_questions(self):
        helped = Machine(Kinds.COUNTING, lookback=4, shorter_clues=True)
        helped.train(data)
        for back in (1, 2, 3, 4):
            table = Machine(Kinds.COUNTING, lookback=back)
            table.train(data[4 - back:])
            for clue, row in table.brain.table.items():
                self.assertEqual(helped.brain.table[clue], row)

    def test_shorter_clues_guesses(self):
        strict, helped = Machine(Kinds.COUNTING, lookback=4), Machine(Kinds.COUNTING, lookback=4, shorter_clues=True)
        strict.train("the cat sat.")
        helped.train("the cat sat.")
        new = [("my c", "a"), ("QQQa", "t")]          # never seen, and with letters it has no card for
        self.assertEqual(helped.count_right(new), 2)
        self.assertRaisesRegex(MachineError, "never seen", strict.guess, "he s")
        self.assertRaisesRegex(MachineError, "never seen", helped.guess, "Q")
        self.assertRaisesRegex(MachineError, "no card for 'Q'", helped.how_wrong, "my c", "Q")

    def test_shorter_clues_is_saved_and_loaded(self):
        helped = Machine(Kinds.COUNTING, lookback=4, shorter_clues=True)
        helped.train(data)
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "helped.json")
            helped.save(path)
            back = load(path)
            self.assertTrue(back.shorter_clues)
            self.assertEqual(back.guess("my c"), helped.guess("my c"))
            self.assertIn("shorter_clues=True", repr(back))
            Machine(Kinds.COUNTING, shorter_clues=True).load(path)
            self.assertRaisesRegex(MachineError, "shorter_clues False", Machine(Kinds.COUNTING, shorter_clues=False).load, path)
            strict = Machine(Kinds.COUNTING, lookback=4)
            strict.train(data)
            strict.save(path)
            self.assertFalse(load(path).shorter_clues)

    def test_only_counting_has_it(self):
        self.assertRaisesRegex(MachineError, "no setting called shorter_clues", Machine, Kinds.AVERAGE, shorter_clues=True)
        self.assertRaisesRegex(MachineError, "True or False", Machine, Kinds.COUNTING, shorter_clues=1)


class SmallFixes(unittest.TestCase):
    def test_a_whole_number_on_a_card(self):
        machine = load("worksheet-one-card")
        machine.pick_up_cards("t")[0][0] = 1
        machine.pick_up_cards("t")[0][1] = 0
        self.assertIn(machine.guess("the "), machine.letters)
        machine.score_all([1, 0])
        machine.find_blame("the ", "c")

    def test_blame_of_an_unknown_letter(self):
        blame = load("worksheet-one-card").find_blame("the ", "c")
        self.assertRaisesRegex(MachineError, "no card for it", blame.of, "z")
        self.assertRaisesRegex(MachineError, "no card for it", blame.of_answer, "z")

    def test_percent_right_needs_questions(self):
        self.assertRaises(MachineError, load(Models.SANKOFA_8).percent_right, [])

    def test_one_letter_only(self):
        machine, two = load("worksheet-one-card"), [("the ", "c")]
        self.assertRaisesRegex(MachineError, "one letter", machine.answer_card, "th")
        self.assertRaisesRegex(MachineError, "one letter", machine.try_change, two, "th", 1, 0.01)

    def test_a_change_that_is_too_large(self):
        machine, two = load("worksheet-one-card"), [("the ", "c")]
        before = machine.average_loss(two)
        self.assertRaisesRegex(MachineError, "too large", machine.try_change, two, "t", 1, 1e6)
        self.assertEqual(machine.average_loss(two), before)

    def test_show_cards_needs_cards(self):
        self.assertRaisesRegex(MachineError, "no cards yet", Machine().show_cards)
