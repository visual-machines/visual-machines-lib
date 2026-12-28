# Every example in the docs folder is run, page by page, so the pages cannot go out of date.
import contextlib, doctest, io, unittest
from pathlib import Path

PAGES = sorted((Path(__file__).resolve().parent.parent / "docs").glob("*.md"))


class DocsFolder(unittest.TestCase):
    def test_every_page(self):
        self.assertTrue(PAGES)
        for page in PAGES:
            with self.subTest(page=page.name):
                report = io.StringIO()
                with contextlib.redirect_stdout(report):
                    result = doctest.testfile(str(page), module_relative=False, encoding="utf-8")
                self.assertEqual(result.failed, 0, report.getvalue())
