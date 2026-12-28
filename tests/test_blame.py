# Is the blame right? Change one number a tiny bit, and see how much the loss moves.
import unittest
from helpers import quiet

class Blame(unittest.TestCase):
    def test_card_machines(self):
        for kind, settings in (("average", {}), ("average", {"cards_per_letter": 2}), ("joined", {})):
            m = quiet(kind, **settings)
            said = m.find_blame("the ", "c").of("t")[0]
            before = m.how_wrong("the ", "c")
            m.brain.cards[m.letters.index("t")][0] += 1e-6
            self.assertAlmostEqual((m.how_wrong("the ", "c") - before) / 1e-6, said, delta=1e-4)

    def test_attention_machines_every_table(self):
        for kind in ("attention", "transformer"):
            m = quiet(kind)
            ids, answers = m.brain.ids("the cat "), m.brain.ids("he cat s")
            for n, t in enumerate(m.brain.tables):
                for table in m.brain.tables:
                    table.b = [[0.0] * len(row) for row in table.v]
                before = m.brain.add_blame(ids, answers)
                row = ids[0] if n == 0 else 0
                said = t.b[row][0]
                t.v[row][0] += 1e-6
                self.assertAlmostEqual((m.brain.add_blame(ids, answers) - before) / 1e-6, said, delta=1e-3)
                t.v[row][0] -= 1e-6
