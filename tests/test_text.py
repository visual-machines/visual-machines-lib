# Reading text and making questions from it.
import unittest
from machine import MachineError, generate_questions, read_text

class Text(unittest.TestCase):
    def test_questions_slide_along_by_one(self):
        self.assertEqual(generate_questions("the cat", 4), [("the ", "c"), ("he c", "a"), ("e ca", "t")])

    def test_text_too_short(self):
        with self.assertRaisesRegex(MachineError, "I need at least 5 letters"):
            generate_questions("the", 4)

    def test_a_file_name_is_not_text(self):
        with self.assertRaisesRegex(MachineError, "looks like a file name"):
            generate_questions("data.txt")

    def test_missing_file(self):
        with self.assertRaisesRegex(MachineError, "Texts that come with the library"):
            read_text("nope.txt")
