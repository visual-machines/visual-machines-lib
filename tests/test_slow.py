# The three full trainings of the articles. They take a few minutes, so they run only when you ask:
#     SLOW=1 python3 -m unittest discover -s tests
import os, unittest
from machine import COURSE_LETTERS, Machine
from helpers import big

@unittest.skipUnless(os.environ.get("SLOW"), "slow: set SLOW=1 to run")
class Slow(unittest.TestCase):
    def train(self, kind, **settings):
        m = Machine(kind, letters=COURSE_LETTERS, **settings)
        loss = m.train(big[:16000], changes=500, show=False)
        questions = m.generate_questions(big[-4000:])       # text kept away from training
        return m, ("%.3f" % loss, "%.1f" % (100 * m.count_right(questions) / len(questions)))

    def test_one_head(self):
        self.assertEqual(self.train("attention", heads=1)[1], ("1.314", "62.1"))

    def test_four_heads(self):
        self.assertEqual(self.train("attention")[1], ("0.914", "73.2"))

    def test_transformer(self):
        m, got = self.train("transformer")
        self.assertEqual(got, ("0.780", "78.6"))
        self.assertEqual([t.v for t in m.brain.tables], [t.v for t in Machine.load("sankofa-transformer").brain.tables])
