# Any letters: emojis, other writing systems, capitals and digits.
import tempfile, unittest
from machine import Machine, MachineError
from machine.cards import COURSE_LETTERS
from machine.text import split_letters

TEXTS = {"emoji": "🐱🐶🐱🐶🎉 🐱🐶🐱🐶🎉 " * 4, "twi": "Ɛte sɛn? Me ho yɛ. Wo ho te sɛn? " * 4,
         "japanese": "ねこはかわいい。いぬもかわいい。" * 4, "joined emojis": "👩🏾‍💻👨‍👩‍👧🇬🇭❤️ ɔ́ 👩🏾‍💻👨‍👩‍👧🇬🇭❤️ ɔ́ " * 4,
         "mixed": "Room 12, Floor 3: OK! Café & crème. " * 4}
KINDS = ("counting", "average", "joined", "attention", "transformer")

class Letters(unittest.TestCase):
    def train(self, kind, text):
        m = Machine(kind)
        m.train(text, show=False, **({} if kind == "counting" else {"changes": 3} if kind in KINDS[3:] else {"rounds": 3}))
        return m

    def test_every_kind_trains_on_any_letters(self):
        for name, text in TEXTS.items():
            for kind in KINDS:
                with self.subTest(text=name, kind=kind):
                    m = self.train(kind, text)
                    self.assertEqual(set(m.letters), set(split_letters(text)))
                    written = m.write("".join(split_letters(text)[:8]), 5, temperature=1)
                    self.assertTrue(set(split_letters(written)) <= set(split_letters(text)))

    def test_an_emoji_is_one_letter(self):
        m = Machine("counting", lookback=2)
        self.assertEqual(m.generate_questions("🐱🐶🎉"), [("🐱🐶", "🎉")])

    def test_letters_come_from_the_text(self):
        m = Machine()
        m.train("the cat sat.", rounds=1, show=False)
        self.assertEqual("".join(m.letters), "the cas.")

    def test_course_letters_when_asked_for(self):
        m = Machine(letters=COURSE_LETTERS)
        m.train("the cat sat.", rounds=1, show=False)
        self.assertEqual("".join(m.letters), COURSE_LETTERS)

    def test_a_brand_new_machine_says_what_to_do(self):
        with self.assertRaisesRegex(MachineError, "Train me first"):
            Machine().guess("the ")

    def test_a_new_letter_after_training(self):
        for kind in KINDS[1:]:
            with self.subTest(kind=kind):
                m = self.train(kind, "the cat sat on the mat. " * 3)
                m.train("the cat sat on the 🧶. " * 3, show=False, **({"changes": 2} if kind in KINDS[3:] else {"rounds": 2}))
                self.assertIn("🧶", m.letters)
                self.assertEqual(len(set(m.letters)), len(m.letters))

    def test_save_and_load(self):
        with tempfile.TemporaryDirectory() as folder:
            for kind in KINDS:
                with self.subTest(kind=kind):
                    m = self.train(kind, TEXTS["emoji"])
                    m.save(folder + "/m.json")
                    again = Machine.load(folder + "/m.json")
                    self.assertEqual(again.write("🐱🐶🐱🐶🎉 🐱", 6), m.write("🐱🐶🐱🐶🎉 🐱", 6))

    def test_unknown_letter_says_what_to_do(self):
        with self.assertRaisesRegex(MachineError, "Train on text that has it"):
            self.train("average", TEXTS["emoji"]).guess("z")


class HalfFlags(unittest.TestCase):
    def test_two_halves_written_in_a_row_stay_two_letters(self):
        for kind in ("counting", "average", "joined", "attention", "transformer"):
            m = Machine(kind, letters=["a", "\U0001F1EC", "\U0001F1ED", " "])
            if kind == "counting":
                m.train("a\U0001F1EC a\U0001F1ED a\U0001F1EC ")
            self.assertTrue(m.write("a", 40, temperature=5))
