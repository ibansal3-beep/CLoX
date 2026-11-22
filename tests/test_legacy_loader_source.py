"""Static regression checks: these do not test model execution."""
import ast
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[1] / "Foundation_X/Foundation_X+/load_weights.py"


def test_loader_parses():
    ast.parse(SOURCE.read_text())


def test_legacy_loader_regressions():
    text = SOURCE.read_text()
    assert "num_classes_list" not in text
    assert "return head(x)" not in text
    assert "nn.ModuleList(" not in text
    assert "return self.head(x)" in text
