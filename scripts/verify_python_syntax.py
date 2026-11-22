#!/usr/bin/env python3
"""Check source syntax without importing or executing training dependencies."""
from pathlib import Path
import sys

root = Path(__file__).resolve().parents[1]
files = sorted(root.rglob("*.py"))
errors = []
for path in files:
    try:
        compile(path.read_bytes(), str(path), "exec")
    except (SyntaxError, UnicodeError) as exc:
        errors.append((path.relative_to(root), str(exc)))
print(f"Checked {len(files)} Python files; syntax errors: {len(errors)}")
for path, error in errors:
    print(f"  {path}: {error}")
sys.exit(bool(errors))
