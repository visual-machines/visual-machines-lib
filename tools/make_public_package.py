"""Make the folder that becomes the public package: python3 tools/make_public_package.py <output folder>

It holds the three kinds of machine only. The rest of the library stays private.
"""
import pathlib, shutil, subprocess, sys, tempfile

root = pathlib.Path(__file__).resolve().parent.parent
out = pathlib.Path(sys.argv[1]).resolve()
with tempfile.TemporaryDirectory() as scratch:
    subprocess.run([sys.executable, str(root / "tools" / "make_cards_only.py"), str(root), str(out),
                    str(pathlib.Path(scratch) / "pack.json")], check=True)
shutil.copy(root / "packaging" / "README.md", out / "README.md")
project = (root / "pyproject.toml").read_text(encoding="utf-8")
old = 'packages = ["machine", "machine.kinds", "machine.parts"]'
assert old in project, "the list of packages in pyproject.toml changed"
links = '''
[project.urls]
Course = "https://ebotwe.dev/writing/series/llm-from-scratch"
"Visual Machines" = "https://visualmachines.app"
"Code for each article" = "https://github.com/botchway44/llm-from-scratch"
'''
project = project.replace(old, 'packages = ["machine", "machine.kinds"]')
assert "\n[tool.setuptools]" in project and "[project.urls]" not in project, "pyproject.toml changed"
project = project.replace("\n[tool.setuptools]", links + "\n[tool.setuptools]", 1)
(out / "pyproject.toml").write_text(project, encoding="utf-8")
