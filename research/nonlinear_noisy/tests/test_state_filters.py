"""049 US1: chunked == batch, truncation causality, EMA equivalence, pykalman agreement, rolling wrapper."""
import numpy as np
import pandas as pd
import pytest

import utils.StateFilters as SF

RNG = np.random.default_rng(0)
N = 3000
LOGP = np.cumsum(RNG.standard_t(4, N) * 0.003) + np.log(100.0)
LOGP[[500, 501, 1700]] = np.nan                       # missing observations
BARS = np.arange(N, dtype=np.int64) + 2_000_000
BARS[2000:] += 7                                      # a 7-bar time gap
RET = np.r_[np.nan, np.diff(LOGP)]
BTC = np.r_[np.nan, RNG.normal(0, 0.002, N - 1)]
Y = 1.3 * np.nan_to_num(BTC) + RNG.normal(0, 0.001, N)

CASES = {
    "level": lambda z, b, s=None: SF.kf_local_level(z, b, 1e-6, 1e-5, state=s),
    "trend": lambda z, b, s=None: SF.kf_local_trend(z, b, 1e-6, 1e-9, 1e-5, state=s),
    "accel": lambda z, b, s=None: SF.kf_trend_accel(z, b, 1e-6, 1e-9, 1e-12, 1e-5, state=s),
    "robust": lambda z, b, s=None: SF.kf_local_trend(z, b, 1e-6, 1e-9, 1e-5, state=s, robust_c=2.5),
    "adaptive": lambda z, b, s=None: SF.kf_local_trend(z, b, 1e-6, 1e-9, 1e-5, state=s, adapt_b=0.02),
    "imm": lambda z, b, s=None: SF.imm_trend_chop(z, b, 1e-5, 1e-6, 1e-9, 1e-7, state=s),
    "bocpd": lambda z, b, s=None: SF.bocpd_returns(np.r_[np.nan, np.diff(z)] if s is None else z, b, Rmax=300, state=s),
    "pf": lambda z, b, s=None: SF.pf_regime_vol(z, b, -13.0, -10.5, n_particles=200, state=s),
    "ms": lambda z, b, s=None: SF.ms_variance(z, b, 4e-6, 4e-5, state=s),
}
INPUT = {"bocpd": RET, "pf": RET, "ms": RET}


def _run(name, z, b, s=None):
    if name == "bocpd":
        return SF.bocpd_returns(z, b, Rmax=300, state=s)
    return CASES[name](z, b, s)


def _vec(o):
    return {k: v for k, v in o.items() if np.ndim(v) == 1}


@pytest.mark.parametrize("name", list(CASES))
def test_chunked_equals_batch(name):
    z = INPUT.get(name, LOGP)
    full, _ = _run(name, z, BARS)
    st, parts = None, []
    for a, b in ((0, 137), (137, 1000), (1000, 2001), (2001, N)):
        o, st = _run(name, z[a:b], BARS[a:b], st)
        parts.append(_vec(o))
    for k, v in _vec(full).items():
        w = np.concatenate([p[k] for p in parts])
        assert np.allclose(v, w, rtol=1e-9, atol=1e-12, equal_nan=True), (name, k)


@pytest.mark.parametrize("name", list(CASES))
def test_truncation_causal(name):
    z = INPUT.get(name, LOGP)
    full, _ = _run(name, z, BARS)
    for j in (50, 777, 1999, 2500):
        o, _ = _run(name, z[:j + 1], BARS[:j + 1])
        for k, v in _vec(full).items():
            assert np.allclose(v[j], o[k][-1], rtol=1e-9, atol=1e-12, equal_nan=True), (name, k, j)


def test_local_level_is_an_ema():
    q, r = 1e-6, 1e-4
    a = SF.ema_alpha_of_local_level(q, r)
    z = LOGP.copy()
    z[np.isnan(z)] = 0
    z = z[:2000]
    o, _ = SF.kf_local_level(z, np.arange(2000), q, r)
    ema = pd.Series(z).ewm(alpha=a, adjust=False).mean().to_numpy()
    assert np.allclose(o["level"][1500:], ema[1500:], atol=1e-6)          # after the initial transient


def test_matches_pykalman_filter():
    from pykalman import KalmanFilter

    z = LOGP[:1000].copy()
    z[np.isnan(z)] = np.nanmean(z)
    F = np.array([[1.0, 1.0], [0.0, 1.0]])
    kf = KalmanFilter(transition_matrices=F, observation_matrices=np.array([[1.0, 0.0]]),
                      transition_covariance=np.diag([1e-6, 1e-9]), observation_covariance=np.array([[1e-5]]),
                      initial_state_mean=np.array([z[0], 0.0]), initial_state_covariance=np.eye(2) * 1e-2)
    m, _ = kf.filter(z)
    st = SF.KFState(F @ np.linalg.inv(F) @ np.array([z[0], 0.0]), np.eye(2) * 1e-2, -1, 1e-5)
    # pykalman's first step updates the initial state without a predict; emulate by back-propagating once
    st = SF.KFState(np.linalg.inv(F) @ np.array([z[0], 0.0]),
                    np.linalg.inv(F) @ (np.eye(2) * 1e-2 - np.diag([1e-6, 1e-9])) @ np.linalg.inv(F).T, -1, 1e-5)
    o, _ = SF.kf_local_trend(z, np.arange(1000), 1e-6, 1e-9, 1e-5, state=st)
    assert np.allclose(o["level"], m[:, 0], rtol=1e-8) and np.allclose(o["velocity"], m[:, 1], rtol=1e-6, atol=1e-12)


def test_tv_beta_recovers_beta_and_is_chunk_invariant():
    o, _ = SF.kf_tv_beta(Y, BTC, BARS, 1e-8, 1e-6, 1e-6)
    assert abs(np.nanmean(o["beta"][1000:]) - 1.3) < 0.05
    a, s = SF.kf_tv_beta(Y[:900], BTC[:900], BARS[:900], 1e-8, 1e-6, 1e-6)
    b, _ = SF.kf_tv_beta(Y[900:], BTC[900:], BARS[900:], 1e-8, 1e-6, 1e-6, state=s)
    assert np.allclose(np.r_[a["beta"], b["beta"]], o["beta"], equal_nan=True)


def test_rolling_wrapper_processes_only_new_candles():
    df = pd.DataFrame({"date": pd.to_datetime(BARS * 900, unit="s", utc=True), "z": LOGP})
    calls = []

    def fn(z, bars, state=None):
        calls.append(len(z))
        return SF.kf_local_trend(z, bars, 1e-6, 1e-9, 1e-5, state=state)

    R = SF.Rolling(fn, lambda d: (d["z"].to_numpy(),))
    a = R.update("X", df.iloc[:2500])
    b = R.update("X", df.iloc[:2501])
    c = R.update("X", df.iloc[100:2600])                 # a sliding buffer, as freqtrade passes
    assert calls == [2500, 1, 99]
    full, _ = SF.kf_local_trend(LOGP, BARS, 1e-6, 1e-9, 1e-5)
    assert np.allclose(c["velocity"].to_numpy(), full["velocity"][100:2600], equal_nan=True)


def test_bar_index_is_unit_independent():
    d = pd.to_datetime(np.array([0, 900, 2700]), unit="s", utc=True)
    for u in ("s", "ms", "ns"):
        assert SF.bar_index(pd.DatetimeIndex(d).as_unit(u)).tolist() == [0, 1, 3]


def test_restart_mid_history_converges_within_warmup():
    """049 T004b (analyze A3): a live buffer starting mid-history converges to the full run."""
    q1, q2, r = 1e-6 * 0.0157, 1e-9 * 0.0157, 1e-6
    z = LOGP.copy()
    full, _ = SF.kf_local_level(z, BARS, q1, r)
    late, _ = SF.kf_local_level(z[1000:], BARS[1000:], q1, r)
    j = 960 - 1
    assert abs(late["level"][j] - full["level"][1000 + j]) <= 1e-6 * abs(full["level"][1000 + j])
    full2, _ = SF.kf_local_trend(z, BARS, q1, q2, r)
    late2, _ = SF.kf_local_trend(z[1000:], BARS[1000:], q1, q2, r)
    assert abs(late2["level"][j] - full2["level"][1000 + j]) <= 1e-6 * abs(full2["level"][1000 + j])
