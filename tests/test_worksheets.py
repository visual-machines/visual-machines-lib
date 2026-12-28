# The two worksheets: average loss at the start, after 1 round, after 2.
import json, unittest
from pathlib import Path
from helpers import quiet
from machine import Machine

class Worksheets(unittest.TestCase):
    def rounds(self, name):
        file = Path(__file__).resolve().parents[1] / "machine/ready" / (name + ".json")
        questions = [(x["clue"], x["answer"]) for x in json.loads(file.read_text())["questions"]]
        m = Machine.load(name)
        m._warned = True
        got = ["%.3f" % m.average_loss(questions)]
        for _ in range(2):
            m.train_on(questions)
            got.append("%.3f" % m.average_loss(questions))
        return got

    def test_one_card(self):
        self.assertEqual(self.rounds("worksheet-one-card"), ["1.867", "1.633", "1.527"])

    def test_two_cards(self):
        self.assertEqual(self.rounds("worksheet-two-cards"), ["1.741", "1.538", "1.351"])
