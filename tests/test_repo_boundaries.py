"""The dataset stands alone (Andrew, 2026-11-05): `petey_dataset` imports nothing from the petey package, and the
benchmark runner (the key builder, the scorer, the printed pass) imports with petey blocked, so it can judge any
method's predictions on its own."""
import ast
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNNER = ["petey_dataset.benchmark.key", "petey_dataset.benchmark.score", "petey_dataset.benchmark.printed",
          "petey_dataset.benchmark.baselines", "petey_dataset.benchmark.services"]


def _imports(p: Path):
    for node in ast.walk(ast.parse(p.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            for a in node.names:
                yield a.name
        elif isinstance(node, ast.ImportFrom) and node.module:
            yield node.module


def test_the_dataset_imports_nothing_from_petey():
    crossings = [(p.name, m) for p in (ROOT / "petey_dataset").rglob("*.py") for m in _imports(p)
                 if m == "petey" or m.startswith("petey.")]
    assert crossings == []


def test_the_runner_imports_with_petey_blocked():
    code = f"""
import builtins, importlib, sys
sys.path[:0] = [{str(ROOT)!r}, {str(ROOT / 'eval')!r}]
real = builtins.__import__
def guard(name, *a, **k):
    if name == "petey" or name.startswith("petey."):
        raise ImportError("the runner imported " + name)
    return real(name, *a, **k)
builtins.__import__ = guard
for m in {RUNNER!r}:
    importlib.import_module(m)
"""
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-800:]
