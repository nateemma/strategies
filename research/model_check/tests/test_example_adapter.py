"""057 T033: the guide's worked example (a model the repo has never seen) produces a card through the CLI, with a
clean instrument; and the example adapter touches the core only through its public interface (SC-005)."""
import ast
import json
from pathlib import Path

from research.model_check import __main__ as CLI
from research.model_check import pipeline as P
from research.model_check.examples import ridge_world

HERE = Path(__file__).resolve().parents[1]


def test_worked_example_produces_a_card(tmp_path, monkeypatch):
    world = ridge_world.make(tmp_path / "world")
    monkeypatch.setenv("MODEL_CHECK_EXAMPLE_DIR", str(world))
    monkeypatch.setattr(P, "require_heavy_ok", lambda path: None)        # the example's prereg is not this repo's
    out = tmp_path / "runs"
    rc = CLI.main(["all", "--adapter", "example_ridge", "--plan", str(world / "plan.json"),
                   "--prereg", str(HERE / "examples" / "preregistration_example.json"), "--out", str(out)])
    assert rc == 0
    d = out / "example_ridge__RidgeExample__ridge_example"
    rep = json.loads((d / "report.json").read_text())
    v = rep["heads"]["pred"]["verdict"]
    assert v["instrument_failures"] == [] and v["verdict"] in ("MODEL_PASS", "MODEL_FAIL")
    assert rep["void_folds"] == []
    assert (d / "card.md").exists()


def test_example_adapter_uses_only_the_public_core_interface():
    tree = ast.parse((HERE / "adapters" / "example_ridge.py").read_text())
    core = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module
            and n.module.startswith("research.model_check.core")}
    assert core == {"research.model_check.core.spec"}
