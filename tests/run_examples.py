"""Run every example and README Python block from a disposable working directory."""

import os
from pathlib import Path
import re
import runpy
import tempfile


def main():
    root = Path(__file__).resolve().parents[1]
    scripts = sorted(p for p in (root / "examples").rglob("*.py") if p.name != "__init__.py")
    readme = (root / "README.md").read_text(encoding="utf-8")
    blocks = re.findall(r"^```python\n(.*?)^```", readme, re.MULTILINE | re.DOTALL)
    previous = Path.cwd()
    with tempfile.TemporaryDirectory() as work:
        try:
            os.chdir(work)
            for path in scripts:
                print(path.relative_to(root), flush=True)
                runpy.run_path(str(path), run_name="__main__")
            for i, block in enumerate(blocks, 1):
                print(f"README example {i}", flush=True)
                exec(compile(block, f"README example {i}", "exec"), {"__name__": "__main__"})
        finally:
            os.chdir(previous)
    print(f"Passed {len(scripts)} scripts and {len(blocks)} README examples.")


if __name__ == "__main__":
    main()
