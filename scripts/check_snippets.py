"""Run every ```python block of prep/pytorch-snippets.md in order, in one namespace. Exit 1 on the first failure."""
import re
import sys
from pathlib import Path

path = Path(sys.argv[1] if len(sys.argv) > 1 else "prep/pytorch-snippets.md")
blocks = re.findall(r"```python\n(.*?)```", path.read_text(), flags=re.S)
ns: dict = {}
for i, code in enumerate(blocks, 1):
    try:
        exec(compile(code, f"{path.name}[block {i}]", "exec"), ns)
    except Exception as e:  # noqa: BLE001
        print(f"block {i} failed: {type(e).__name__}: {e}\n---\n{code}")
        sys.exit(1)
print(f"{len(blocks)} blocks ran")
