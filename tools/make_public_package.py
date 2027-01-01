"""Make the folder that becomes the public package: python3 tools/make_public_package.py <output folder>

It holds the whole library, with the page that PyPI shows and the links.
"""
import pathlib, shutil, sys

root = pathlib.Path(__file__).resolve().parent.parent
out = pathlib.Path(sys.argv[1]).resolve()
if out.exists():
    sys.exit("The output folder is already there: %s" % out)
shutil.copytree(root / "machine", out / "machine", ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".DS_Store"))
shutil.copy(root / "LICENSE", out / "LICENSE")
shutil.copy(root / "packaging" / "README.md", out / "README.md")
project = (root / "pyproject.toml").read_text(encoding="utf-8")
links = '''
[project.urls]
Course = "https://ebotwe.dev/writing/series/llm-from-scratch"
"Visual Machines" = "https://visualmachines.app"
"Code for each article" = "https://github.com/botchway44/llm-from-scratch"
'''
assert "\n[tool.setuptools]" in project and "[project.urls]" not in project, "pyproject.toml changed"
project = project.replace("\n[tool.setuptools]", links + "\n[tool.setuptools]", 1)
(out / "pyproject.toml").write_text(project, encoding="utf-8")
print("made", out)
