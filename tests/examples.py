# Runs the examples you see when you hover, and the ones in docs/. A "# →" comment says what
# the line above (or the same line) gives, and it is checked.
import ast, contextlib, doctest, io, os, re, tempfile
import machine

BLOCK = re.compile(r"^([ \t]*)```python\n(.*?)^\1```", re.M | re.S)


def blocks(text):
    for found in BLOCK.finditer(text):
        pad = found[1]
        yield "".join(line[len(pad):] if line.startswith(pad) else line.lstrip() for line in found[2].splitlines(True))


def run_block(code, names):
    lines = code.split("\n")
    statements = ast.parse(code).body
    for i, node in enumerate(statements):
        stop = statements[i + 1].lineno - 1 if i + 1 < len(statements) else len(lines)
        after = lines[node.end_lineno - 1:stop]
        want = "".join(line.split("# →", 1)[1][1:] + "\n" for line in after if "# →" in line)
        source = "\n".join(lines[node.lineno - 1:node.end_lineno])
        printed = io.StringIO()
        try:
            with contextlib.redirect_stdout(printed):
                if isinstance(node, ast.Expr):
                    value = eval(compile(ast.Expression(node.value), source, "eval"), names)
                    if value is not None:
                        print(repr(value))
                else:
                    exec(compile(ast.Module([node], []), source, "exec"), names)
            got = printed.getvalue()
        except Exception as problem:
            if not want.startswith("error: "):
                raise
            got = "error: %s\n" % problem
        # notes the library prints along the way are not results
        got = "".join(l for l in got.splitlines(True) if not l.startswith(("(not trained yet", "(new letters")))
        if want and not doctest.OutputChecker().check_output(want, got, doctest.ELLIPSIS):
            raise AssertionError("%s\nshould give:\n%sbut gives:\n%s" % (source, want, got))


def check(text, extra=()):
    """Run every example in one text, in a folder of its own. Returns how many blocks ran."""
    names = {name: getattr(machine, name) for name in machine.__all__}
    names.update(extra)
    here, ran = os.getcwd(), 0
    with tempfile.TemporaryDirectory() as folder:
        os.chdir(folder)
        try:
            for code in blocks(text):
                run_block(code, names)
                ran += 1
        finally:
            os.chdir(here)
    return ran
