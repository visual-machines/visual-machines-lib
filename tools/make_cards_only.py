"""Make the cards-only copy of the library: python3 make_cards_only.py <library folder> <output folder> <json file>"""
import json, pathlib, sys

source, out, packed = map(pathlib.Path, sys.argv[1:])
LEAVE_OUT = {"looking.py", "kinds/attention.py", "kinds/transformer.py", "ready/sankofa-transformer.json",
             "ready/sankofa-answers.json"}
EDITS = {
    "kinds/__init__.py": [('KINDS = ("counting", "average", "joined", "attention", "transformer")',
                           'KINDS = ("counting", "average", "joined")')],
    "kind_names.py": [('    ATTENTION = "attention"\n    """Every letter chooses how much to take from the letters before it."""\n\n', ''),
                      ('    TRANSFORMER = "transformer"\n    """Attention and a little thinking, stacked in blocks. The strongest, and the slowest to train."""\n\n', ''),
                      ("five kinds", "three kinds")],
    "models.py": [('    SANKOFA_TRANSFORMER = "sankofa-transformer"\n    """A trained transformer: 2 blocks, 500 changes. Looks back 8 letters."""\n\n', ''),
                    ('    SANKOFA_ANSWERS = "sankofa-answers"\n    """A transformer that reads who had which dish, and answers about one friend: 2 blocks, 12 words."""\n\n', '')],
}
# Help-text examples that need a machine the copy does not have.
EDITS["machine.py"] = [
    ("There are five kinds:", "There are three kinds:"),
    ('      "attention"    every letter chooses how much to take from the letters before it\n'
     '      "transformer"  blocks that look, think, add and normalise\n', ''),
    ("which of the five machines", "which of the three machines"),
    ('            Machine.load(Models.SANKOFA_TRANSFORMER).write("the ", 16)    # → \'the old dog and the \'\n', ''),
    ('\n            A transformer counts changes instead of rounds (use 500 or so; 2 here, to be quick):\n\n'
     '            ```python\n            machine = Machine(Kinds.TRANSFORMER)\n'
     '            loss = machine.train("the cat sat on the mat. " * 4, changes=2)\n            ```\n', ''),
    ('\n            If you chose a kind or a setting that the saved machine does not have, it says so:\n\n'
     '            ```python\n            Machine(Kinds.TRANSFORMER).load(Models.SANKOFA_8)\n'
     '            # → error: You made a machine with kind transformer, but "sankofa-8" has kind joined...\n            ```\n', ''),
]
# Settings that only the other kinds use: the copy says so, and does not name those kinds in its help.
EDITS["machine.py"] += [
    ("        heads: attention kinds: how many looks side by side\n        blocks: transformer: how many blocks\n",
     "        heads, blocks: not used by these three machines\n"),
    ("(42, or 1 for attention and\n            transformer). Same seed,", "(42 unless you\n            change it). Same seed,"),
    ("is added up, then every number moves one step against its blame. For attention and transformer, one\n"
     "        change does the same with 32 short pieces of the text.\n", "is added up, then every number moves one step against its blame.\n"),
    ("changes: attention and transformer: how many changes, each from 32 pieces of text (500)", "changes: not used by these three machines"),
    ("            attention and transformer give back the loss of the last 100 changes; the others give nothing\n", "            nothing\n"),
    ("memory: attention kinds: also keep what is needed to carry on training exactly", "memory: not used by these three machines"),
    ('        if kind == "attention" and blocks not in (None, 1):\n'
     '            raise MachineError("An attention machine has one look. For more blocks, make a transformer.")\n', ""),
    ('self.brain.state(memory) if self.kind in ("attention", "transformer") else self.brain.state()', "self.brain.state()"),
]
EDITS["machine.py"] += [
    ("from .looking import Looking\n", ""), ("class Machine(Looking):", "class Machine:"),
    ('        if self.brain.TRAIN_WORD == "changes":\n'
     '            return self._train_on_look(questions, rounds, until, changes, guess_from, restart, show)\n', ""),
    ('        if self.brain.TRAIN_WORD == "changes":\n            return self._blame_look([(clue, answer)])\n', ""),
    ('        if self.brain.TRAIN_WORD == "changes":\n            return self._blame_look(questions)\n', ""),
    ('        if self.brain.TRAIN_WORD == "changes":\n            return self._change_look(blame)\n', ""),
    ('        if looks:\n            scores = self._scorer(keep)     # it also counts the multiplications\n', ""),
]
EDITS["machine.py"] += [
    ('''% (_a(kind).capitalize(), name, " Use blocks= to make this one deeper."
                                      if (kind, name) == ("transformer", "layers") else ""))''', "% (_a(kind).capitalize(), name))"),
    (" It works on the joined and average machines.%s", " It works on the joined and average machines."),
]
EDITS["files.py"] = [("Which of the five machines", "Which of the three machines"),
                     ('        kind_of({"kind": "transformer"})    # → \'transformer\'\n', '')]
EDITS["__init__.py"] = [("the five kinds of machine", "the three kinds of machine"),
                        ("from machine.parts.maths import softmax", "from machine.shares import turn_into_shares")]
EDITS["shapes.py"] = [("    from .kinds.attention import Brain as AttentionBrain\n", ""),
                      ('"CountingBrain", "AttentionBrain"]', '"CountingBrain"]'),
                      ("""class LookBack(Protocol):
    \"""Sends blame back through one look. shares says who looked where: head, then letter.
    given is the blame that came in, once it was sent back.\"""
    shares: List[Grid]
    given: Grid

    def __call__(self, blame: Grid) -> Grid: ...


class StackBack(Protocol):
    \"""Sends blame back through a whole transformer. shares and looks have one entry for each look.\"""
    shares: List[List[Grid]]
    looks: List[LookBack]

    def __call__(self, blame: Grid) -> Grid: ...


RunBack = Union[LookBack, StackBack]

Memory = TypedDict("Memory", {"m": List[Grid], "s": List[Grid], "picker": List[int]})

""", ""),
                      ("    from typing import Protocol, TypedDict\n", "    from typing import TypedDict\n"),
                      ("has neither\n    Protocol, TypedDict = object, lambda", "does not have it\n    TypedDict = lambda"),
                      ("Kept = Tuple[Grid, Grid]                             # the labels and the contents of the words already read\n", ""),
                      ("Back = Callable[[Grid], Grid]                        # sends blame backwards through one step\n", ""),
                      (""""shorter_clues": bool, "size": int, "heads": int, "blocks": int, "seed": int, "changes": int, "tables": List[Grid], "memory": Memory,""",
                       """"shorter_clues": bool, "seed": int,""")]
EDITS["kinds/__init__.py"].append(('"counting", "average", "joined", "attention" or "transformer"', '"counting", "average" or "joined"'))
EDITS["errors.py"] = [("counting, average, joined, attention, transformer", "counting, average, joined")]
if out.exists():
    sys.exit("The output folder is already there: %s" % out)
files = {}
for path in sorted((source / "machine").rglob("*")):
    name = path.relative_to(source / "machine").as_posix()
    if path.is_dir() or "__pycache__" in name or name in LEAVE_OUT or name.startswith("parts/"):
        continue
    text = path.read_text(encoding="utf-8")
    for old, new in EDITS.get(name, []):
        assert old in text, "%s: the text to change is not there: %r" % (name, old)
        text = text.replace(old, new)
    for word in ("ATTENTION =", "TRANSFORMER ="):
        assert word not in text, name
    if name.endswith(".py"):                    # the help of the copy must not name what it does not have
        for word in ("attention", "transformer"):
            assert word not in text.lower(), "%s still names %s" % (name, word)
    for gone in ("machine.parts", ".parts", "kinds.attention", "kinds.transformer"):
        assert gone not in text, "%s still names %s, which is not in the copy" % (name, gone)
    files["machine/" + name] = text
    (out / "machine" / name).parent.mkdir(parents=True, exist_ok=True)
    (out / "machine" / name).write_text(text, encoding="utf-8")
licence = (source / "LICENSE").read_text(encoding="utf-8")     # the copy is public, so it carries the licence
files["LICENSE"] = licence
(out / "LICENSE").write_text(licence, encoding="utf-8")
packed.write_text(json.dumps(files, ensure_ascii=False), encoding="utf-8")
print(len(files), "files,", packed.stat().st_size, "bytes")
