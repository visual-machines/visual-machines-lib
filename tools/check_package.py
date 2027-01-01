"""Stop the release if the package is not the whole library, or holds more than that:
python3 tools/check_package.py <dist folder>
"""
import pathlib, sys, tarfile, zipfile

root = pathlib.Path(__file__).resolve().parent.parent
NEVER = {"__pycache__", ".DS_Store", "saved", "tests", "tools", "practice", "practice.py"}
# Every file of machine/, as it is in this repository
library = {p.relative_to(root).as_posix(): p.read_bytes() for p in (root / "machine").rglob("*")
           if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc" and p.name != ".DS_Store"}
licence = (root / "LICENSE").read_bytes()
page = (root / "packaging" / "README.md").read_bytes()

dist = pathlib.Path(sys.argv[1])
wheels, sources = list(dist.glob("*.whl")), list(dist.glob("*.tar.gz"))
assert len(wheels) == 1 and len(sources) == 1, "expected one wheel and one source file, found %s" % (wheels + sources)
for path in wheels + sources:
    if path.suffix == ".whl":
        with zipfile.ZipFile(path) as z:
            files = {n: z.read(n) for n in z.namelist() if not n.endswith("/")}
        # what the wheel itself adds
        added = {n for n in files if n.split("/")[0].endswith(".dist-info")}
        assert any(n.endswith("/LICENSE") and files[n] == licence for n in added), "%s has no licence" % path.name
        needed = library
    else:
        with tarfile.open(path) as t:       # everything sits in one folder: visual_machines-<version>/
            files = {m.name.split("/", 1)[1]: t.extractfile(m).read() for m in t.getmembers() if not m.isdir()}
        added = {n for n in files if n in ("PKG-INFO", "setup.cfg", "pyproject.toml")
                 or n.split("/")[0].endswith(".egg-info")}
        assert "pyproject.toml" in files and "PKG-INFO" in files, "%s cannot be installed" % path.name
        needed = dict(library, **{"LICENSE": licence, "README.md": page})
    for name in files:
        assert not NEVER.intersection(name.split("/")) and not name.endswith(".pyc"), \
            "%s holds %s, which must not ship" % (path.name, name)
    missing = sorted(set(needed) - set(files))
    assert not missing, "%s is missing %s" % (path.name, ", ".join(missing))
    extra = sorted(set(files) - set(needed) - added)
    assert not extra, "%s holds more than the library: %s" % (path.name, ", ".join(extra))
    changed = sorted(n for n in needed if files[n] != needed[n])
    assert not changed, "%s: not the same as in the repository: %s" % (path.name, ", ".join(changed))
    print(path.name, len(files), "files, the whole library and nothing else")
