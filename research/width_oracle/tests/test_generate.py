"""044 T010: arm set, plan copies and generated class source."""
import ast
import json

import pytest

from research.width_oracle import common as C
from research.width_oracle import generate as G


@pytest.fixture
def pr():
    return C.prereg()


def test_census_stage_is_only_the_census_at_k_one(pr):
    a = G.arms(pr, None, None, "census")
    assert a == {"census": ({"mode": "census"}, 1.0)}


def test_gate_needs_k_and_adds_off_and_perfect(pr):
    with pytest.raises(SystemExit):
        G.arms(pr, None, None, "gate")
    a = G.arms(pr, 1.2, None, "gate")
    assert list(a) == ["census", "off", "perfect"] and a["perfect"] == ({"mode": "perfect"}, 1.2)


def test_ladder_needs_calibration_and_has_the_043_grid(pr):
    with pytest.raises(SystemExit):
        G.arms(pr, 1.2, None, "ladder")
    g = pr["grid_if_gate_passes"]
    calib = {"k": {f"{b:.2f}": 0.1 * i for i, b in enumerate(g["magnitude_nominal_BA"], 1)}}
    a = G.arms(pr, 1.2, calib, "ladder")
    n = 3 + len(g["seeds"]) * (len(g["flip_p"]) + len(g["magnitude_nominal_BA"]))
    assert len(a) == n and "replay" not in a
    assert "replay" in G.arms(pr, 1.2, calib, "replay")


@pytest.mark.parametrize("e0", [False, True])
def test_plan_copies_windows_and_names_arms(e0):
    src = json.loads((C.E0_PLAN if e0 else C.WF_PLAN).read_text())
    cls = G.classes("perfect")[int(e0)]
    p = G.plan_for(src, cls, "perfect", e0)
    keys = ("fold_id", "train_timerange", "test_timerange", "model_dir")
    assert [{k: f[k] for k in keys} for f in p["folds"]] == [{k: f[k] for k in keys} for f in src["folds"]]
    assert p["thresholds"] == src["thresholds"] and p["params_snapshot"] == src["params_snapshot"]
    assert p["model_source"] and p["base_strategy"] == cls
    tags = [f["arm_tag"] for f in p["folds"]]
    assert len(set(tags)) == len(tags) and all(t.startswith("wx_perfect") for t in tags)
    assert all(f["strategy_class"] == f"{cls}_{f['fold_id']}" for f in p["folds"])


def test_template_parses_and_subclasses_the_base():
    src = G.TEMPLATE.format(tag="census", cls="X_census", base=C.WF_BASE, cfg={"mode": "census"}, K=1.0)
    tree = ast.parse(src)
    cls = [n for n in tree.body if isinstance(n, ast.ClassDef)][0]
    assert cls.name == "X_census" and cls.bases[0].id == C.WF_BASE


def test_sweep_complete_needs_all_folds():
    from research.width_oracle.sweep import complete
    assert complete("[05:00:00] DONE 15/15 folds in 3.1 min -> x", 15)
    assert not complete("[05:00:00] DONE 0/15 folds in 16 min -> x", 15)
    assert not complete("[05:00:00] DONE 13/15 folds", 15)
    assert not complete("REFUSED: x", 15)
