"""Pack the whole library into one JSON file, for Python in a browser: python3 make_full.py <library folder> <json file>"""
import json, pathlib, sys

source, packed = map(pathlib.Path, sys.argv[1:])
files = {}
for path in sorted((source / "machine").rglob("*")):
    if path.is_file() and "__pycache__" not in path.parts and path.name != ".DS_Store":
        files[path.relative_to(source).as_posix()] = path.read_text(encoding="utf-8")
files["LICENSE"] = (source / "LICENSE").read_text(encoding="utf-8")
packed.write_text(json.dumps(files, ensure_ascii=False), encoding="utf-8")
print(len(files), "files,", packed.stat().st_size, "bytes")
