"""050 T013: literal gate rule, verdict precedence."""
import numpy as np
import pandas as pd

from research.koopman_dmd.gates import gates_from
from research.koopman_dmd.verdict import decide


def test_source_gate_literal():
    q = pd.DataFrame({"k_dom_modulus": [1.01, 1.01, 0.99, np.nan], "k_dom_complex": [1, 0, 1, 1],
                      "k_spectral_radius": [1.01, 1.01, 0.99, 1.0]})
    g = gates_from(q, "own")
    assert g["C1_own_source_rule"].tolist() == [1, 0, 0, -1]
    assert g["C2_own_radius_ge1"].tolist() == [1, 1, 0, -1]
    assert g["C3_own_dom_decaying"].tolist() == [0, 0, 1, -1]


def test_verdict():
    assert decide({"instrument_ok": False}, {}, {})["verdict"] == "INSTRUMENT_FAILED"
    assert decide({"instrument_ok": True, "passed": []}, {"leads": []}, {"candidates": []})["verdict"] == "NO_CANDIDATE"
    v = decide({"instrument_ok": True, "passed": ["k_vol_mode_amp"]}, {"leads": ["16"]}, {"candidates": []})
    assert [c["label"] for c in v["candidates"]] == ["SIGNAL", "SIZER"]
