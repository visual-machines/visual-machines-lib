"""Stop the release if a private part got in: python3 tools/check_package.py <dist folder>"""
import pathlib, sys, tarfile, zipfile

PRIVATE = ("looking.py", "attention", "transformer", "sankofa-answers", "machine/parts/")
files = list(pathlib.Path(sys.argv[1]).glob("*.whl")) + list(pathlib.Path(sys.argv[1]).glob("*.tar.gz"))
assert len(files) == 2, "expected one wheel and one source file, found %s" % files
for path in files:
    if path.suffix == ".whl":
        with zipfile.ZipFile(path) as z:
            texts = {n: z.read(n) for n in z.namelist()}
    else:
        with tarfile.open(path) as t:
            texts = {m.name: t.extractfile(m).read() for m in t.getmembers() if m.isfile()}
    for name, data in texts.items():
        for word in PRIVATE:
            assert word not in name, "%s holds the private file %s" % (path.name, name)
        if name.endswith((".py", ".md")):
            assert b"transformer" not in data.lower(), "%s: %s names a private part" % (path.name, name)
    print(path.name, len(texts), "files, nothing private")
