# Every example you see when you hover is run, so what you read there is true.
import importlib, inspect, pkgutil, unittest
import machine
from examples import check


def documented():
    """Every module, class and function of the library, with the module it lives in."""
    names = ["machine"] + [m.name for m in pkgutil.walk_packages(machine.__path__, "machine.")]
    for name in names:
        module = importlib.import_module(name)
        yield name, module.__doc__, module
        for key, thing in vars(module).items():
            if getattr(thing, "__module__", None) != name or not (inspect.isclass(thing) or inspect.isfunction(thing)):
                continue
            yield "%s.%s" % (name, key), thing.__doc__, module
            if inspect.isclass(thing):
                for part, value in vars(thing).items():
                    function = getattr(value, "function", None) or getattr(value, "__func__", None) or getattr(value, "fget", None) or value
                    if inspect.isfunction(function) and part != "_load":
                        yield "%s.%s.%s" % (name, key, part), function.__doc__, module


class HoverExamples(unittest.TestCase):
    def test_every_example(self):
        ran = 0
        for name, text, module in documented():
            with self.subTest(name):
                ran += check(text or "", vars(module))
        self.assertGreater(ran, 140)

    def test_no_prompt_marks(self):
        for name, text, _ in documented():
            self.assertNotIn(">>>", text or "", name)
