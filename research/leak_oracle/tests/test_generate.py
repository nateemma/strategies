import ast
import json

import pytest

from research.leak_oracle import common as C
from research.leak_oracle import generate as G


def _calib(pr):
    return {"k": {f"{b:.2f}": 1.0 + i for i, b in enumerate(pr["grid"]["magnitude_nominal_BA"])}}


def test_arm_grid_matches_preregistration():
    pr = C.prereg()
    a = G.arms(pr, _calib(pr))
    g = pr["grid"]
    n = 2 + len(g["flip_p"]) * len(g["seeds"]) + len(g["magnitude_nominal_BA"]) * len(g["seeds"]) + 1
    assert len(a) == n == 68
    assert a["off"] == ("Ichimoku_LO", {"mode": "off"})
    assert a["flip_p35_s4"][1] == {"mode": "flip", "p": 0.35, "seed": 4}
    assert a["mag_b80_s2"][1]["mode"] == "magnitude" and a["mag_b80_s2"][1]["seed"] == 2
    assert a["replay_logistic"][1]["mode"] == "replay"
    assert all(cls.startswith("Ichimoku_LO") for cls, _ in a.values())


@pytest.mark.parametrize("base", ["Ichimoku_LO", "Ichimoku_LO_nohtf"])
def test_template_sets_only_leak_oracle(base):
    src = G.TEMPLATE.format(tag="flip_p30_s1", cls=f"{base}_flip_p30_s1",
                            cfg={"mode": "flip", "p": 0.3, "seed": 1}, base=base)
    tree = ast.parse(src)
    cls = [n for n in tree.body if isinstance(n, ast.ClassDef)][0]
    assert [b.id for b in cls.bases] == [base]
    assigns = [t.id for n in cls.body if isinstance(n, ast.Assign) for t in n.targets]
    assert assigns == ["LEAK_ORACLE"]


def test_plans_validate_and_share_the_source_windows():
    src = json.loads(C.SRC_PLAN.read_text())
    p, e0 = G.plans_for(src, "Ichimoku_LO_flip_p30_s1", "flip_p30_s1")
    assert p["validated"] and e0["validated"], (p["validation_errors"], e0["validation_errors"])
    assert [f["test_timerange"] for f in p["folds"]] == [f["test_timerange"] for f in src["folds"]]
    assert p["run_id"] == "lo_flip_p30_s1" and e0["run_id"] == "lo_flip_p30_s1_e0"
    assert e0["folds"][0]["test_timerange"] == "20220101-20230101" and e0["no_model"]
