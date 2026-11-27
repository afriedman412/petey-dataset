"""Blueprints are read with libyaml, never the pure-Python parser (Andrew, 2026-11-19: the fast parser everywhere;
2026-11-27: "it shouldn't run"): `yaml.CSafeLoader` directly, no fallback, so a missing libyaml fails at the first read
instead of running ~5x slower. The same check as petey's tests/test_yaml_loader.py."""
import re
import subprocess
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
SLOW = re.compile(r"yaml\.(safe_load|safe_load_all|full_load|unsafe_load|load_all)\(|yaml\.(SafeLoader|FullLoader|Loader|"
                  r"UnsafeLoader|BaseLoader)\b")


def test_libyaml_installed():
    assert yaml.__with_libyaml__ and hasattr(yaml, "CSafeLoader"), "PyYAML was built without libyaml"


def test_no_slow_parser_left():
    files = subprocess.run(["git", "ls-files", "*.py"], cwd=REPO, capture_output=True, text=True, check=True).stdout.split()
    slow = [f for f in files if f != "tests/test_yaml_loader.py"
            and SLOW.search((REPO / f).read_text(encoding="utf-8", errors="replace"))]
    assert not slow, f"use yaml.load(..., Loader=yaml.CSafeLoader): {slow}"
