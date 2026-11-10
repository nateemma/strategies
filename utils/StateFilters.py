"""Causal, rolling state-space filters for noisy market series (study 049, research/nonlinear_noisy).

Every filter is a forward recursion with a persistent state: running it once over a series, or in chunks
carrying the returned state, gives identical outputs; no backward (smoother) pass is ever used, so a value at
bar t depends only on bars <= t. Inputs are log prices / log returns at a fixed scale (no per-window
re-standardisation -- the flaw that made the old `FBB_KalmanSIMD` impossible to update incrementally).

Bars are indexed by absolute time (`bar_index` = epoch seconds // 900 for 15m). A missing bar (gap in time,
or a NaN observation) is a prediction-only step, so a chunk boundary or a gap never changes the recursion.

    filters (all `run(...) -> (outputs dict, state)`):
      kf_local_level      level                        (steady state == an EMA)
      kf_local_trend      level, velocity              (~ Holt / double exponential smoothing)
      kf_trend_accel      level, velocity, acceleration
      (robust=c, adapt=b options on the three above: Huber-inflated R for |innovation| > c sigma;
       covariance-matching online R estimate with EMA weight b, exposing signal-to-noise)
      imm_trend_chop      IMM over {trending, choppy, turbulent} level/velocity models -> mode probabilities
      bocpd_returns       Bayesian online changepoint detection (Normal-Gamma, constant hazard, truncated)
      kf_tv_beta          time-varying alpha/beta of pair returns on a reference (BTC) return series
      ms_variance         Hamilton filter, 2-state Markov-switching variance of returns (filtered, never smoothed)
      pf_regime_vol       bootstrap particle filter, 2-regime (calm/turbulent) stochastic volatility;
                          counter-based random numbers (splitmix64 of seed, bar, particle) => chunk-invariant

`Rolling` wraps any of them per pair for freqtrade: only candles newer than the cached state are processed.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from numba import njit

BAR_SECONDS = 900
MAX_GAP_STEPS = 96          # a longer gap is bridged by this many prediction-only steps (and flagged)
LOG2PI = math.log(2.0 * math.pi)


# ----------------------------------------------------------------------------------------------- helpers
def bar_index(dates) -> np.ndarray:
    d = pd.DatetimeIndex(pd.to_datetime(dates, utc=True)).as_unit("ns")     # asi8 follows the unit (pandas 2)
    return (d.asi8 // 10**9 // BAR_SECONDS).astype(np.int64)


@njit(cache=True)
def _gap_steps(prev_bar: int, bar: int) -> int:
    if prev_bar < 0:
        return 0
    g = bar - prev_bar - 1
    if g < 0:
        g = 0
    return g if g < MAX_GAP_STEPS else MAX_GAP_STEPS


# ------------------------------------------------------------------------------------- linear Kalman core
@njit(cache=True)
def _kf_core(z, bars, Hs, F, Q, R0, x0, P0, prev_bar, robust_c, adapt_b, r_floor, R_state):
    """Scalar-observation linear Kalman filter (Joseph-form update), one pass, carried state.
    z: (T,) observations (NaN = missing); Hs: (T, n) observation rows; returns per-bar arrays and final state."""
    T, n = Hs.shape
    xs = np.empty((T, n))
    ps = np.empty((T, n))
    innov = np.full(T, np.nan)
    svar = np.full(T, np.nan)
    rr = np.empty(T)
    gapf = np.zeros(T, np.int8)
    x = x0.copy()
    P = P0.copy()
    R = R_state
    ll = 0.0
    I = np.eye(n)
    for t in range(T):
        g = _gap_steps(prev_bar, bars[t])
        if g > 0:
            if bars[t] - prev_bar - 1 > MAX_GAP_STEPS:
                gapf[t] = 1
            for _ in range(g):
                x = F @ x
                P = F @ P @ F.T + Q
        x = F @ x
        P = F @ P @ F.T + Q
        h = Hs[t]
        if not np.isnan(z[t]) and not np.isnan(h).any():
            hp = P @ h
            s_prior = h @ hp
            y = z[t] - h @ x
            Reff = R
            S = s_prior + Reff
            if robust_c > 0.0:
                a = abs(y) / math.sqrt(S)
                if a > robust_c:
                    Reff = R * (a / robust_c)          # Huber-type inflation of the measurement noise
                    S = s_prior + Reff
            K = hp / S
            x = x + K * y
            A = I - np.outer(K, h)
            P = A @ P @ A.T + np.outer(K, K) * Reff
            P = 0.5 * (P + P.T)
            ll += -0.5 * (LOG2PI + math.log(S) + y * y / S)
            innov[t] = y
            svar[t] = S
            if adapt_b > 0.0:                        # covariance matching: E[y^2] = HPH' + R
                est = y * y - s_prior
                if est < r_floor:
                    est = r_floor
                R = (1.0 - adapt_b) * R + adapt_b * est
        xs[t] = x
        for i in range(n):
            ps[t, i] = P[i, i]
        rr[t] = R
        prev_bar = bars[t]
    return xs, ps, innov, svar, rr, gapf, x, P, prev_bar, R, ll


@dataclass
class KFState:
    x: np.ndarray
    P: np.ndarray
    prev_bar: int = -1
    R: float = 0.0


def _models(kind: str, q: tuple, r: float):
    if kind == "level":
        F = np.array([[1.0]])
        Q = np.diag([q[0]])
    elif kind == "trend":
        F = np.array([[1.0, 1.0], [0.0, 1.0]])
        Q = np.diag([q[0], q[1]])
    elif kind == "accel":
        F = np.array([[1.0, 1.0, 0.5], [0.0, 1.0, 1.0], [0.0, 0.0, 1.0]])
        Q = np.diag([q[0], q[1], q[2]])
    else:
        raise ValueError(kind)
    return F, Q


def kf_run(z: np.ndarray, bars: np.ndarray, kind: str, q: tuple, r: float, state: KFState | None = None,
           robust_c: float = 0.0, adapt_b: float = 0.0, Hs: np.ndarray | None = None) -> tuple[dict, KFState]:
    """Run a level / trend / accel Kalman filter on z (log price). Returns outputs and the carried state."""
    F, Q = _models(kind, q, r)
    n = F.shape[0]
    z = np.asarray(z, float)
    if Hs is None:
        h = np.zeros(n)
        h[0] = 1.0
        Hs = np.tile(h, (len(z), 1))
    if state is None:
        first = z[np.isfinite(z)][0] if np.isfinite(z).any() else 0.0
        x0 = np.zeros(n)
        x0[0] = first
        state = KFState(x0, np.eye(n) * (r * 1e3 + 1e-8), -1, r)
    xs, ps, innov, svar, rr, gapf, x, P, pb, R, ll = _kf_core(
        z, np.asarray(bars, np.int64), np.ascontiguousarray(Hs, float), F, Q, float(r), state.x, state.P,
        int(state.prev_bar), float(robust_c), float(adapt_b), float(r) * 1e-3, float(state.R))
    out = {"level": xs[:, 0], "level_var": ps[:, 0], "innov": innov, "innov_var": svar,
           "nis": innov * innov / svar, "r_est": rr, "gap": gapf, "loglik": ll}
    if n >= 2:
        out["velocity"] = xs[:, 1]
        out["velocity_var"] = ps[:, 1]
        out["velocity_z"] = xs[:, 1] / np.sqrt(ps[:, 1])
    if n >= 3:
        out["accel"] = xs[:, 2]
    if adapt_b > 0:
        out["snr"] = Q[0, 0] / rr
    return out, KFState(x, P, pb, R)


def kf_local_level(z, bars, q, r, state=None, **kw):
    return kf_run(z, bars, "level", (q,), r, state, **kw)


def kf_local_trend(z, bars, q_level, q_vel, r, state=None, **kw):
    return kf_run(z, bars, "trend", (q_level, q_vel), r, state, **kw)


def kf_trend_accel(z, bars, q_level, q_vel, q_acc, r, state=None, **kw):
    return kf_run(z, bars, "accel", (q_level, q_vel, q_acc), r, state, **kw)


def ema_alpha_of_local_level(q: float, r: float) -> float:
    """Steady-state Kalman gain of the local-level model = the equivalent EMA alpha."""
    p = 0.5 * (q + math.sqrt(q * q + 4.0 * q * r))      # steady-state prior variance solves p^2 - q p - q r = 0
    return p / (p + r)


def kf_tv_beta(y: np.ndarray, x: np.ndarray, bars: np.ndarray, q_alpha: float, q_beta: float, r: float,
               state: KFState | None = None) -> tuple[dict, KFState]:
    """Time-varying alpha/beta: y_t = alpha_t + beta_t x_t + e_t, (alpha, beta) random walks."""
    x = np.asarray(x, float)
    Hs = np.stack([np.ones(len(x)), x], axis=1)
    if state is None:
        state = KFState(np.array([0.0, 1.0]), np.diag([1e-4, 1.0]), -1, r)
    F = np.eye(2)
    Q = np.diag([q_alpha, q_beta])
    xs, ps, innov, svar, rr, gapf, xx, P, pb, R, ll = _kf_core(
        np.asarray(y, float), np.asarray(bars, np.int64), Hs, F, Q, float(r), state.x, state.P,
        int(state.prev_bar), 0.0, 0.0, float(r) * 1e-3, float(state.R))
    return ({"alpha": xs[:, 0], "beta": xs[:, 1], "beta_var": ps[:, 1], "resid": innov, "resid_var": svar,
             "resid_z": innov / np.sqrt(svar), "loglik": ll}, KFState(xx, P, pb, R))


# ------------------------------------------------------------------------------------------------ IMM
@njit(cache=True)
def _imm_core(z, bars, Fs, Qs, Rs, PI, xs0, Ps0, mu0, prev_bar):
    """Interacting multiple models (Blom & Bar-Shalom) over M linear models sharing a 2-d state (level, vel)."""
    T = len(z)
    M = Fs.shape[0]
    n = Fs.shape[1]
    mus = np.empty((T, M))
    xc = np.empty((T, n))
    X = xs0.copy()
    P = Ps0.copy()
    mu = mu0.copy()
    h = np.zeros(n)
    h[0] = 1.0
    for t in range(T):
        g = _gap_steps(prev_bar, bars[t])
        steps = g + 1
        for st in range(steps):
            # mixing
            cbar = PI.T @ mu
            Xm = np.zeros((M, n))
            Pm = np.zeros((M, n, n))
            for j in range(M):
                for i in range(M):
                    w = PI[i, j] * mu[i] / cbar[j]
                    Xm[j] += w * X[i]
            for j in range(M):
                for i in range(M):
                    w = PI[i, j] * mu[i] / cbar[j]
                    d = X[i] - Xm[j]
                    Pm[j] += w * (P[i] + np.outer(d, d))
            lik = np.ones(M)
            last = st == steps - 1
            for j in range(M):
                x = Fs[j] @ Xm[j]
                Pj = Fs[j] @ Pm[j] @ Fs[j].T + Qs[j]
                if last and not np.isnan(z[t]):
                    hp = Pj @ h
                    S = h @ hp + Rs[j]
                    y = z[t] - h @ x
                    K = hp / S
                    x = x + K * y
                    A = np.eye(n) - np.outer(K, h)
                    Pj = A @ Pj @ A.T + np.outer(K, K) * Rs[j]
                    lik[j] = math.exp(-0.5 * y * y / S) / math.sqrt(2.0 * math.pi * S)
                X[j] = x
                P[j] = 0.5 * (Pj + Pj.T)
            mu = cbar * lik
            s = mu.sum()
            if s <= 0.0 or not np.isfinite(s):
                mu = cbar.copy()
            else:
                mu = mu / s
            for j in range(M):                       # floor so no mode dies numerically
                if mu[j] < 1e-12:
                    mu[j] = 1e-12
            mu = mu / mu.sum()
        mus[t] = mu
        xc[t] = (mu[:, None] * X).sum(0)
        prev_bar = bars[t]
    return mus, xc, X, P, mu, prev_bar


@dataclass
class IMMState:
    X: np.ndarray
    P: np.ndarray
    mu: np.ndarray
    prev_bar: int = -1


IMM_MODES = ("trend", "chop", "turbulent")


def imm_trend_chop(z, bars, r: float, q_level: float, q_vel_trend: float, q_vel_chop: float, turb_mult: float = 10.0,
                   p_stay: float = 0.995, state: IMMState | None = None) -> tuple[dict, IMMState]:
    """IMM over three (level, velocity) models: trend (persistent velocity), chop (velocity reverts to 0 each bar,
    i.e. no persistent drift), turbulent (chop with turb_mult x the noise)."""
    Fs = np.array([[[1.0, 1.0], [0.0, 1.0]], [[1.0, 1.0], [0.0, 0.0]], [[1.0, 1.0], [0.0, 0.0]]])
    Qs = np.array([np.diag([q_level, q_vel_trend]), np.diag([q_level, q_vel_chop]),
                   np.diag([q_level * turb_mult, q_vel_chop * turb_mult])])
    Rs = np.array([r, r, r * turb_mult])
    M = 3
    PI = np.full((M, M), (1.0 - p_stay) / (M - 1))
    np.fill_diagonal(PI, p_stay)
    z = np.asarray(z, float)
    if state is None:
        first = z[np.isfinite(z)][0]
        state = IMMState(np.tile(np.array([first, 0.0]), (M, 1)), np.tile(np.eye(2) * r * 1e3, (M, 1, 1)),
                         np.full(M, 1.0 / M), -1)
    mus, xc, X, P, mu, pb = _imm_core(z, np.asarray(bars, np.int64), Fs, Qs, Rs, PI, state.X, state.P,
                                      state.mu, int(state.prev_bar))
    out = {f"p_{m}": mus[:, i] for i, m in enumerate(IMM_MODES)}
    out["level"], out["velocity"] = xc[:, 0], xc[:, 1]
    return out, IMMState(X, P, mu, pb)


# ---------------------------------------------------------------------------------------------- BOCPD
@njit(cache=True)
def _bocpd_core(r, bars, hazard, mu0, kappa0, alpha0, beta0, Rmax, prob, muv, kap, alp, bet, prev_bar):
    """Adams & MacKay (2007) with a Normal-Gamma prior on returns; run length truncated at Rmax."""
    T = len(r)
    exp_rl = np.full(T, np.nan)
    p_short = np.full(T, np.nan)
    map_rl = np.full(T, -1, np.int64)
    for t in range(T):
        x = r[t]
        if not np.isnan(x):
            # predictive Student-t for each run length
            pred = np.empty(Rmax)
            for k in range(Rmax):
                df = 2.0 * alp[k]
                scale2 = bet[k] * (kap[k] + 1.0) / (alp[k] * kap[k])
                lp = (math.lgamma(0.5 * (df + 1.0)) - math.lgamma(0.5 * df) - 0.5 * math.log(math.pi * df * scale2)
                      - 0.5 * (df + 1.0) * math.log1p((x - muv[k]) ** 2 / (df * scale2)))
                pred[k] = math.exp(lp)
            growth = prob * pred * (1.0 - hazard)
            cp = (prob * pred * hazard).sum()
            newp = np.empty_like(prob)
            newp[0] = cp
            newp[1:] = growth[:-1]
            newp[-1] += growth[-1]                   # mass past Rmax stays in the last bin
            s = newp.sum()
            prob = newp / s if s > 0 else newp
            # posterior update of the Normal-Gamma per run length
            muN = (kap * muv + x) / (kap + 1.0)
            kN = kap + 1.0
            aN = alp + 0.5
            bN = bet + kap * (x - muv) ** 2 / (2.0 * (kap + 1.0))
            muv2 = np.empty_like(muv)
            kap2 = np.empty_like(kap)
            alp2 = np.empty_like(alp)
            bet2 = np.empty_like(bet)
            muv2[0], kap2[0], alp2[0], bet2[0] = mu0, kappa0, alpha0, beta0
            muv2[1:], kap2[1:], alp2[1:], bet2[1:] = muN[:-1], kN[:-1], aN[:-1], bN[:-1]
            muv2[-1], kap2[-1], alp2[-1], bet2[-1] = muN[-1], kN[-1], aN[-1], bN[-1]
            muv, kap, alp, bet = muv2, kap2, alp2, bet2
        rl = np.arange(Rmax).astype(np.float64)
        exp_rl[t] = (prob * rl).sum()
        p_short[t] = prob[:17].sum()
        map_rl[t] = np.argmax(prob)
        prev_bar = bars[t]
    return exp_rl, p_short, map_rl, prob, muv, kap, alp, bet, prev_bar


@dataclass
class BOCPDState:
    prob: np.ndarray
    mu: np.ndarray
    kappa: np.ndarray
    alpha: np.ndarray
    beta: np.ndarray
    prev_bar: int = -1


def bocpd_returns(r, bars, hazard_bars: float = 960.0, var0: float = 1e-5, Rmax: int = 1000,
                  state: BOCPDState | None = None) -> tuple[dict, BOCPDState]:
    """BOCPD on log returns: expected run length, P(run length <= 16 bars), MAP run length."""
    a0, k0 = 1.0, 1.0
    b0 = var0 * a0
    if state is None:
        prob = np.zeros(Rmax)
        prob[0] = 1.0
        state = BOCPDState(prob, np.zeros(Rmax), np.full(Rmax, k0), np.full(Rmax, a0), np.full(Rmax, b0), -1)
    e, ps, mp, prob, mu, ka, al, be, pb = _bocpd_core(
        np.asarray(r, float), np.asarray(bars, np.int64), 1.0 / hazard_bars, 0.0, k0, a0, b0, Rmax,
        state.prob, state.mu, state.kappa, state.alpha, state.beta, int(state.prev_bar))
    return ({"exp_run_length": e, "p_short_run": ps, "map_run_length": mp},
            BOCPDState(prob, mu, ka, al, be, pb))


# ----------------------------------------------------------------------------------- particle filter
@njit(cache=True)
def _splitmix(x):
    x = (x + np.uint64(0x9E3779B97F4A7C15))
    z = x
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))


@njit(cache=True)
def _u01(seed, bar, i, k):
    h = _splitmix(np.uint64(seed) * np.uint64(1000003) + np.uint64(bar))
    h = _splitmix(h ^ (np.uint64(i) * np.uint64(0x632BE59BD9B4E019)) ^ np.uint64(k))
    return (float(h >> np.uint64(11)) + 0.5) / 9007199254740992.0


@njit(cache=True)
def _pf_core(r, bars, seed, mu_h, phi, sig_h, p_stay, H, S, W, prev_bar):
    """Bootstrap PF for r_t ~ N(0, exp(h_t)), h_t = mu_s + phi (h_{t-1} - mu_s) + sig_h eps, s Markov 2-state.
    Particles (H log-vol, S regime) and weights W carried; random numbers from (seed, bar, particle)."""
    T = len(r)
    N = len(H)
    p_turb = np.empty(T)
    eh = np.empty(T)
    for t in range(T):
        b = bars[t]
        steps = _gap_steps(prev_bar, b) + 1
        for st in range(steps):
            bb = b - (steps - 1 - st)
            for i in range(N):
                if _u01(seed, bb, i, 0) > p_stay:
                    S[i] = 1 - S[i]
                u1 = _u01(seed, bb, i, 1)
                u2 = _u01(seed, bb, i, 2)
                e = math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)
                m = mu_h[S[i]]
                H[i] = m + phi * (H[i] - m) + sig_h * e
        x = r[t]
        if not np.isnan(x):
            lw = np.empty(N)
            for i in range(N):
                v = math.exp(H[i])
                lw[i] = math.log(W[i] + 1e-300) - 0.5 * (math.log(2.0 * math.pi * v) + x * x / v)
            mx = lw.max()
            W = np.exp(lw - mx)
            W = W / W.sum()
            ess = 1.0 / (W * W).sum()
            if ess < 0.5 * N:                          # systematic resampling, offset from the counter RNG
                c = np.cumsum(W)
                u0 = _u01(seed, b, N, 3) / N
                idx = np.empty(N, np.int64)
                j = 0
                for i in range(N):
                    u = u0 + i / N
                    while j < N - 1 and c[j] < u:
                        j += 1
                    idx[i] = j
                H = H[idx].copy()
                S = S[idx].copy()
                W = np.full(N, 1.0 / N)
        p_turb[t] = (W * S).sum()
        eh[t] = (W * H).sum()
        prev_bar = b
    return p_turb, eh, H, S, W, prev_bar


@dataclass
class PFState:
    H: np.ndarray
    S: np.ndarray
    W: np.ndarray
    prev_bar: int = -1


def pf_regime_vol(r, bars, mu_calm: float, mu_turb: float, phi: float = 0.98, sig_h: float = 0.15,
                  p_stay: float = 0.995, n_particles: int = 500, seed: int = 49,
                  state: PFState | None = None) -> tuple[dict, PFState]:
    """P(turbulent regime) and E[log variance] from a 2-regime stochastic-volatility particle filter."""
    if state is None:
        N = n_particles
        S = np.zeros(N, np.int64)
        S[N // 2:] = 1
        H = np.where(S == 1, mu_turb, mu_calm).astype(float)
        state = PFState(H, S, np.full(N, 1.0 / N), -1)
    pt, eh, H, S, W, pb = _pf_core(np.asarray(r, float), np.asarray(bars, np.int64), int(seed),
                                   np.array([mu_calm, mu_turb]), phi, sig_h, p_stay,
                                   state.H.copy(), state.S.copy(), state.W.copy(), int(state.prev_bar))
    return {"p_turbulent": pt, "exp_log_var": eh}, PFState(H, S, W, pb)


# ------------------------------------------------------------------------- Markov-switching variance
@njit(cache=True)
def _ms_core(r, bars, mu, var, P, xi, prev_bar):
    """Hamilton (1989) filter: r_t ~ N(mu_s, var_s), s a 2-state Markov chain with transition P[i, j]."""
    T = len(r)
    p_high = np.empty(T)
    ll = 0.0
    for t in range(T):
        steps = _gap_steps(prev_bar, bars[t]) + 1
        for _ in range(steps):
            xi = P.T @ xi
        x = r[t]
        if not np.isnan(x):
            f = np.empty(2)
            for k in range(2):
                f[k] = math.exp(-0.5 * (x - mu[k]) ** 2 / var[k]) / math.sqrt(2.0 * math.pi * var[k])
            num = xi * f
            s = num.sum()
            if s > 0.0 and np.isfinite(s):
                xi = num / s
                ll += math.log(s)
        p_high[t] = xi[1]
        prev_bar = bars[t]
    return p_high, xi, prev_bar, ll


@dataclass
class MSState:
    xi: np.ndarray
    prev_bar: int = -1


def ms_variance(r, bars, var_low: float, var_high: float, p_ll: float = 0.995, p_hh: float = 0.98,
                mu: float = 0.0, state: MSState | None = None) -> tuple[dict, MSState]:
    """Filtered P(high-variance state) of returns (state 1 = high variance)."""
    P = np.array([[p_ll, 1.0 - p_ll], [1.0 - p_hh, p_hh]])
    if state is None:
        state = MSState(np.array([0.5, 0.5]), -1)
    ph, xi, pb, ll = _ms_core(np.asarray(r, float), np.asarray(bars, np.int64), np.array([mu, mu]),
                              np.array([var_low, var_high]), P, state.xi.copy(), int(state.prev_bar))
    return {"p_high_var": ph, "loglik": ll}, MSState(xi, pb)


# ------------------------------------------------------------------------------------- rolling wrapper
@dataclass
class Rolling:
    """Per-pair incremental driver for freqtrade: `update(pair, df)` processes only candles newer than the
    cached state and returns all outputs aligned to df's dates. A dataframe that starts after the cache, or a
    cache that does not cover df's first date, re-runs from df's start (e.g. a restart with a ~920-bar buffer)."""
    fn: callable
    inputs: callable                          # df -> tuple of positional arrays (before bars)
    kwargs: dict = field(default_factory=dict)
    cache: dict = field(default_factory=dict)

    def update(self, pair: str, df: pd.DataFrame) -> pd.DataFrame:
        dates = pd.DatetimeIndex(pd.to_datetime(df["date"], utc=True))
        c = self.cache.get(pair)
        if c is not None and len(c["out"]) and c["out"].index[0] <= dates[0] and c["last"] in dates:
            new = dates > c["last"]
            if new.any():
                sub = df.loc[new]
                o, st = self.fn(*self.inputs(sub), bar_index(sub["date"]), state=c["state"], **self.kwargs)
                add = pd.DataFrame({k: v for k, v in o.items() if np.ndim(v) == 1}, index=dates[new])
                c["out"] = pd.concat([c["out"], add])
                c["state"], c["last"] = st, dates[-1]
        else:
            o, st = self.fn(*self.inputs(df), bar_index(df["date"]), **self.kwargs)
            c = {"out": pd.DataFrame({k: v for k, v in o.items() if np.ndim(v) == 1}, index=dates),
                 "state": st, "last": dates[-1]}
            self.cache[pair] = c
        return c["out"].reindex(dates).reset_index(drop=True)
