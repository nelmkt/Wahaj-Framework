"""Check the files of the repository against MANIFEST_SHA256.txt, or write that list again.

usage: python code/src/check_manifest.py            size and SHA-256 of every listed file, and of the unpacked panels
       python code/src/check_manifest.py --write    new list (uses git to know which files belong to the repository)
"""
import gzip
import hashlib
import re
import subprocess
import sys
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "MANIFEST_SHA256.txt"
LINE = re.compile(r"(#?) *([0-9a-f]{64}) +(\d+)  (.+)")


def row(data, path):
    return f"{hashlib.sha256(data).hexdigest()}  {len(data):>10}  {path}"


def contents(path, panel=False):
    """The bytes of a listed file. A panel that has not been unpacked yet is read from its .gz file."""
    if panel and not (ROOT / path).exists():
        return gzip.decompress((ROOT / (path + ".gz")).read_bytes())
    return (ROOT / path).read_bytes()


def write():
    try:
        names = subprocess.run(["git", "-C", str(ROOT), "ls-files", "-z"], capture_output=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        raise SystemExit("--write needs git and a clone of the repository") from None
    files = sorted(n for n in names.decode("utf-8").split("\0") if n and n != MANIFEST.name)
    lines = ["# sha256, bytes, path of every file in the repository except this list.",
             "# The lines that start with # are the panels after unpacking the .gz files:"]
    lines += ["# " + row(gzip.decompress(contents(n)), n[:-3]) for n in files if n.endswith(".csv.gz")]
    lines += [row(contents(n), n) for n in files]
    MANIFEST.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def main():
    if "--write" in sys.argv[1:]:
        write()
    listed = [m.groups() for m in map(LINE.fullmatch, MANIFEST.read_text(encoding="utf-8").splitlines()) if m]
    wrong = []
    for mark, sha, size, path in listed:
        try:
            ok = row(contents(path, bool(mark)), path) == f"{sha}  {size:>10}  {path}"
        except (OSError, EOFError, zlib.error):   # missing, or a damaged .gz file
            ok = False
        if not ok:
            wrong.append(path)
    print(*(f"differs or is missing: {path}" for path in wrong), sep="\n", end="\n" if wrong else "")
    print(f"{len(listed) - len(wrong)} of {len(listed)} entries of {MANIFEST.name} match")
    return 1 if wrong or not listed else 0


if __name__ == "__main__":
    raise SystemExit(main())
