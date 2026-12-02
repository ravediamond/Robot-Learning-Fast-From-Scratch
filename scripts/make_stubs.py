"""Turn solution files into exercise files.

Used to build the core exercises (`bank/`) on `master` from the `solutions` branch. Labs and LeetCode are stored
as exercises on `master` and as solutions on `solutions` directly (they come with their own stubs).

    python scripts/make_stubs.py bank

Two markers:
- A block between `# >>> SOLUTION` and `# <<< SOLUTION` becomes `raise NotImplementedError("TODO")`.
- A line ending in `#@bug <buggy code>` has its code replaced by the buggy code (debug exercises);
  `#@bug <deleted>` removes the line.
"""
import re
import sys
from pathlib import Path

BUG = re.compile(r"^(\s*)(.*?)\s*#@bug (.*)$")


def stub(text: str) -> str:
    out, skipping = [], False
    for line in text.splitlines():
        s = line.strip()
        if s == "# >>> SOLUTION":
            indent = line[: len(line) - len(line.lstrip())]
            out.append(f'{indent}raise NotImplementedError("TODO")')
            skipping = True
            continue
        if s == "# <<< SOLUTION":
            skipping = False
            continue
        if skipping:
            continue
        m = BUG.match(line)
        if m:
            indent, _, buggy = m.groups()
            if buggy.strip() != "<deleted>":
                out.append(f"{indent}{buggy}")
            continue
        out.append(line)
    return "\n".join(out) + "\n"


def main(root: str) -> None:
    for path in sorted(Path(root).rglob("*.py")):
        if path.name.startswith("test_"):
            continue
        text = path.read_text()
        if "# >>> SOLUTION" in text or "#@bug" in text:
            path.write_text(stub(text))
            print("stubbed", path)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "bank")
