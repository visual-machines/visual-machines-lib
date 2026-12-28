# Every example in the documentation is run, so what you read when you hover is true.
import doctest, importlib, pkgutil
import machine

def load_tests(loader, tests, pattern):
    names = ["machine"] + [m.name for m in pkgutil.walk_packages(machine.__path__, "machine.")]
    for name in names:
        tests.addTests(doctest.DocTestSuite(importlib.import_module(name)))
    return tests
