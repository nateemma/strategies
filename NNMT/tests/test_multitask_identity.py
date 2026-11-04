"""041 R1: generalising Predictors/MLXClassifierMultiTask (task list / class counts per instance) must leave the
six-task NNMT path bit-identical. GOLDEN is the weight hash of a 2-epoch LSTM_RAW training on a fixed synthetic
set, recorded on the trainer BEFORE the 041 change (2026-11-01)."""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import pytest

STRAT = Path(__file__).resolve().parents[2]
for p in (STRAT, STRAT / "NNMT"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

mx = pytest.importorskip("mlx.core")

#: recorded on the unchanged trainer (T003); a change here means the six-task path changed numerically
GOLDEN = "470c10674986a90b11a03fbad6bd1649077a2cd16abc26999827003eebea7237"


def _data(n: int, rng) -> tuple[np.ndarray, dict]:
    from Predictors.MLXClassifierMultiTask import TASK_NAMES

    X = rng.normal(size=(n, 16, 32)).astype(np.float32)
    y = {t: np.eye(3, dtype=np.float32)[rng.integers(0, 3, n)] for t in TASK_NAMES}
    return X, y


def train_hash(tmp_path) -> str:
    from mlx.utils import tree_flatten

    from NNMT.NNMTClassifierMLX import NNMTClassifierMLX_LSTM_Raw

    rng = np.random.default_rng(0)
    Xtr, ytr = _data(512, rng)
    Xte, yte = _data(128, rng)
    mx.random.seed(0)
    np.random.seed(0)
    clf = NNMTClassifierMLX_LSTM_Raw("SOL/USDT", 16, 32)
    clf.set_model_path(str(tmp_path / "ident_lstmraw.safetensors"))
    clf.max_epochs = 2
    clf.batch_size = 128
    clf.task_weights_override = {"trading": 4.0, "regime": 0.0, "risk": 1.0, "momentum": 1.0, "flow": 1.0,
                                 "profit": 0.0}
    clf.entropy_penalty_weight = {"trading": 0.5}
    clf.train(Xtr, Xte, ytr, yte, force_train=True)
    h = hashlib.sha256()
    for k, v in sorted(tree_flatten(clf.model.parameters()), key=lambda kv: kv[0]):
        h.update(k.encode())
        h.update(np.asarray(v).tobytes())
    return h.hexdigest()


def test_six_task_training_is_bit_identical(tmp_path):
    got = train_hash(tmp_path)
    if GOLDEN is None:
        pytest.fail(f"record GOLDEN = {got!r} (run on the unchanged trainer)")
    assert got == GOLDEN


def _row_weight_hash(tmp_path, w_fn) -> str:
    """train_hash with a row weight on the trading loss (041 MT2W's opt-in hook)."""
    from mlx.utils import tree_flatten

    from NNMT.NNMTClassifierMLX import NNMTClassifierMLX_LSTM_Raw

    rng = np.random.default_rng(0)
    Xtr, ytr = _data(512, rng)
    Xte, yte = _data(128, rng)
    ytr["_w"], yte["_w"] = w_fn(512), w_fn(128)
    mx.random.seed(0)
    np.random.seed(0)
    clf = NNMTClassifierMLX_LSTM_Raw("SOL/USDT", 16, 32)
    clf.set_model_path(str(tmp_path / "rw_lstmraw.safetensors"))
    clf.max_epochs = 2
    clf.batch_size = 128
    clf.task_weights_override = {"trading": 4.0, "regime": 0.0, "risk": 1.0, "momentum": 1.0, "flow": 1.0,
                                 "profit": 0.0}
    clf.entropy_penalty_weight = {"trading": 0.5}
    clf.row_weights = {"trading": "_w"}
    clf.train(Xtr, Xte, ytr, yte, force_train=True)
    h = hashlib.sha256()
    for k, v in sorted(tree_flatten(clf.model.parameters()), key=lambda kv: kv[0]):
        h.update(k.encode())
        h.update(np.asarray(v).tobytes())
    return h.hexdigest()


def test_row_weights_of_one_are_bit_identical_and_others_reach_the_loss(tmp_path):
    assert _row_weight_hash(tmp_path, lambda n: np.ones(n, np.float32)) == GOLDEN
    assert _row_weight_hash(tmp_path, lambda n: np.linspace(0.25, 1.75, n).astype(np.float32)) != GOLDEN
