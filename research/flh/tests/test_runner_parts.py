"""058 T027 / T035 / T031: matrix resume never retrains a complete cell; a plug-in architecture registers and trains;
the promotion rule decides on the committed conditions."""
import json
from dataclasses import replace

import numpy as np
import pytest


def test_matrix_resume_skips_complete(tmp_path, monkeypatch):
    from research.flh import cells as C
    from research.flh import inputs as I
    from research.flh import matrix as M
    from research.flh import runner as RU

    monkeypatch.setattr(I, "labels_dir", lambda n: tmp_path / f"L{n}")
    monkeypatch.setattr(I, "inputs_dir", lambda n: (tmp_path / f"I{n}", None))
    monkeypatch.setattr(M, "HERE", tmp_path)
    (tmp_path / "matrices").mkdir()
    mf = tmp_path / "m.json"
    mf.write_text(json.dumps({"name": "t", "labels": [{"name": "a"}], "inputs": [{"name": "raw8", "windows": [16, 64]}],
                              "archs": [{"name": "LSTM_RAW", "sizes": ["m", "l"]}]}))
    done, ran = set(), []
    monkeypatch.setattr(C, "is_complete", lambda h, f, m: h in done)
    monkeypatch.setattr(RU, "run_cell", lambda c, m: (ran.append(c.hash()), done.add(c.hash()), {})[-1])
    monkeypatch.setattr("research.model_check.core.busy.busy", lambda: [])
    # interrupted after 2 cells: those are complete; the resumed run trains only the other 2
    cells = C.load_matrix(mf).cells
    done.update(c.hash() for c in cells[:2])
    M.run_matrix(str(mf), require_gate=False)
    assert sorted(ran) == sorted(c.hash() for c in cells[2:])
    ran.clear()
    M.run_matrix(str(mf), require_gate=False)
    assert ran == []


@pytest.mark.slow
def test_plugin_arch_trains(tmp_path):
    from research.flh.examples import tiny_gru  # noqa: F401  (registers TINY_GRU)
    from research.flh.recipe import PRODUCTION
    from research.flh.tests.test_core import FOLD, _pairs
    from research.flh.train import build_model, predict_test, train_fold
    from research.flh.windows import fold_data

    fd = fold_data(_pairs(), FOLD, 8, 8)
    model = build_model("TINY_GRU", "s", 8, 2, seed=1)
    train_fold(model, fd, replace(PRODUCTION, max_epochs=1, batch_size=1024), 1, tmp_path)
    p = predict_test(model, fd)
    assert p.shape[1] == 3 and np.allclose(p.sum(1), 1, atol=1e-4)


def test_promotion_rule():
    from research.flh.promote import decide

    good = {e: {"ret": (0.53, [0.51, 0.55]), "lin": (0.51, None), "tree": (0.52, None), "top10": 5.0,
                "m_lin": (0.02, [-0.01, 0.05]), "m_tree": (0.01, [-0.02, 0.04])} for e in ("early", "late")}
    assert decide(good)["promoted"]
    bad = json.loads(json.dumps(good))
    bad["late"]["top10"] = -1.0
    assert not decide(bad)["promoted"]
    bad2 = json.loads(json.dumps(good))
    bad2["early"]["ret"] = [0.53, [0.49, 0.57]]
    assert not decide(bad2)["promoted"]


@pytest.mark.slow
def test_mlp_trains_with_one_row_tail_batch(tmp_path):
    """m1 cells cc8ce1d2fa5f / cc48471ce76e: a 1-row last batch crashed BatchNorm; it is now skipped."""
    from research.flh.recipe import PRODUCTION
    from research.flh.tests.test_core import FOLD, _pairs
    from research.flh.train import build_model, train_fold
    from research.flh.windows import fold_data

    fd = fold_data(_pairs(), FOLD, 8, 8)
    n = len(fd.windows("train")[1])
    model = build_model("MLP", "m", 8, 2, seed=1)
    train_fold(model, fd, replace(PRODUCTION, max_epochs=1, batch_size=n - 1, train_stride=1), 1, tmp_path)
