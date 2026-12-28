# Every example in the docs folder is run, page by page, so the pages cannot go out of date.
import unittest
from pathlib import Path
from examples import check

PAGES = sorted((Path(__file__).resolve().parent.parent / "docs").glob("*.md"))


class DocsFolder(unittest.TestCase):
    def test_every_page(self):
        self.assertTrue(PAGES)
        for page in PAGES:
            with self.subTest(page=page.name):
                check(page.read_text(encoding="utf-8"))
