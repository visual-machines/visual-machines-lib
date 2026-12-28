# The average machine: the numbers of "Changing the numbers" and "More text, or two cards?".
import unittest
from machine import MachineError
from helpers import data, quiet, trained

class Average(unittest.TestCase):
    def test_before_training(self):
        m = quiet()
        q = m.generate_questions(data)
        self.assertEqual("%.3f" % m.average_loss(q), "3.162")
        self.assertEqual("%.2f" % (100 * m.shares("the ")["c"]), "5.36")

    def test_one_step_on_one_question(self):
        m = quiet()
        blame = m.find_blame("the ", "c")
        self.assertEqual("%.3f" % blame.of("t")[0], "0.076")
        m.change_cards(blame)
        self.assertEqual("%.3f" % m.pick_up_cards("t")[0][0], "-0.488")

    def test_100_rounds(self):
        self.assertEqual(trained(100)[1:], ("2.737", 84))

    def test_two_cards_8_numbers(self):
        self.assertEqual(trained(400, numbers_per_card=8, cards_per_letter=2)[1:], ("1.596", 230))

    def test_new_letters_get_new_cards(self):
        m = quiet()
        m.train("a kid sat on the mat.", rounds=2, show=False)
        self.assertIn("k", m.letters)

    def test_it_does_not_take_changes(self):
        with self.assertRaisesRegex(MachineError, "does not take changes"):
            quiet().train(data, changes=3)
