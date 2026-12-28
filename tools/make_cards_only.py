"""Make the cards-only copy of the library: python3 make_cards_only.py <library folder> <output folder> <json file>"""
import json, pathlib, sys

source, out, packed = map(pathlib.Path, sys.argv[1:])
LEAVE_OUT = {"kinds/attention.py", "kinds/transformer.py", "ready/sankofa-transformer.json"}
EDITS = {
    "kinds/__init__.py": [('KINDS = ("counting", "average", "joined", "attention", "transformer")',
                           'KINDS = ("counting", "average", "joined")')],
    "kind_names.py": [('    ATTENTION = "attention"\n    """Every letter chooses how much to take from the letters before it."""\n\n', ''),
                      ('    TRANSFORMER = "transformer"\n    """Attention and a little thinking, stacked in blocks. The strongest, and the slowest to train."""\n\n', ''),
                      ("five kinds", "three kinds")],
    "models.py": [('    SANKOFA_TRANSFORMER = "sankofa-transformer"\n    """A trained transformer: 2 blocks, 500 changes. Looks back 8 letters."""\n\n', '')],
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
EDITS["files.py"] = [("Which of the five machines", "Which of the three machines"),
                     ('        kind_of({"kind": "transformer"})    # → \'transformer\'\n', '')]
EDITS["__init__.py"] = [("the five kinds of machine", "the three kinds of machine"),
                        ("from machine.parts.maths import softmax", "from machine.shares import turn_into_shares")]
EDITS["shapes.py"] = [("    from .kinds.attention import Brain as AttentionBrain\n", ""),
                      ('"CountingBrain", "AttentionBrain"]', '"CountingBrain"]')]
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
