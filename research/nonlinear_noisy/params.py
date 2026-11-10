"""049 T005 (R2): per-pair MLE fits on 2021 (Nelder-Mead on log parameters); log-median for pairs without
>= 90 days of 2021 data; defaults on failure -> results/params.json. No P&L is read.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.nonlinear_noisy.params
"""
from __future__ import annotations

import sys
import time

import numpy as np
from scipy.optimize import minimize

import utils.StateFilters as SF
from research.nonlinear_noisy import common as C

MAXFEV = 300
#: R2 amendment: the 2021 MLE drives r -> 0 and q_vel -> 0 on every pair (a 15m close is its own best estimate),
#: so the trend family is tuned as a smoother: q_level gives the steady-state gain of an EMA of span SPAN,
#: r = the pair's 2021 one-bar return variance, q_vel = KAPPA * q_level. The MLE fit is kept as `trend_mle`.
SPAN = 16
KAPPA = 1e-3


def q_for_span(span: float, r: float) -> float:
    a = 2.0 / (span + 1.0)
    return a * a * r / (1.0 - a)
DEFAULTS = {"trend": {"q_level": 2e-6, "q_vel": 2e-11, "r": 1e-6},
            "ms": {"var_low": 2e-6, "var_high": 2e-5, "p_ll": 0.995, "p_hh": 0.98}}


def fit_trend(z: np.ndarray, bars: np.ndarray) -> dict:
    v = np.nanvar(np.diff(z))

    def nll(th):
        q1, q2, r = np.exp(th)
        o, _ = SF.kf_local_trend(z, bars, q1, q2, r)
        return -o["loglik"] if np.isfinite(o["loglik"]) else 1e30

    x0 = np.log([v / 2, v * 1e-5, v / 2])
    res = minimize(nll, x0, method="Nelder-Mead", options={"maxfev": MAXFEV, "xatol": 1e-3, "fatol": 1e-3})
    q1, q2, r = np.exp(res.x)
    return {"q_level": float(q1), "q_vel": float(q2), "r": float(r), "loglik": float(-res.fun),
            "converged": bool(res.success), "nfev": int(res.nfev)}


def fit_ms(r: np.ndarray, bars: np.ndarray) -> dict:
    v = np.nanvar(r)

    def unpack(th):
        a, b = np.exp(th[0]), np.exp(th[1])
        lo, hi = min(a, b), max(a, b)
        return lo, hi, 1 / (1 + np.exp(-th[2])), 1 / (1 + np.exp(-th[3]))

    def nll(th):
        lo, hi, pl, ph = unpack(th)
        o, _ = SF.ms_variance(r, bars, lo, hi, pl, ph)
        return -o["loglik"] if np.isfinite(o["loglik"]) else 1e30

    x0 = np.array([np.log(v * 0.4), np.log(v * 4), np.log(0.995 / 0.005), np.log(0.98 / 0.02)])
    res = minimize(nll, x0, method="Nelder-Mead", options={"maxfev": MAXFEV, "xatol": 1e-3, "fatol": 1e-3})
    lo, hi, pl, ph = unpack(res.x)
    return {"var_low": float(lo), "var_high": float(hi), "p_ll": float(pl), "p_hh": float(ph),
            "loglik": float(-res.fun), "converged": bool(res.success), "nfev": int(res.nfev)}


def fit_pair(pair: str, btc_r=None) -> dict:
    d = C.load(pair)
    d = d[d["date"] < C.FIT_END]
    z = np.log(d["close"].to_numpy(float))
    bars = SF.bar_index(d["date"])
    r = np.r_[np.nan, np.diff(z)]
    out = {"n_bars": int(len(d)), "first": str(d["date"].min()), "last": str(d["date"].max())}
    if len(d) < C.FIT_MIN_DAYS * 96 * 0.9:
        out["qualified"] = False
        return out
    out["qualified"] = True
    out["trend_mle"] = fit_trend(z, bars)
    v = float(np.nanvar(r))
    out["trend"] = {"q_level": q_for_span(SPAN, v), "q_vel": KAPPA * q_for_span(SPAN, v), "r": v,
                    "span": SPAN, "kappa": KAPPA, "converged": True}
    out["ms"] = fit_ms(r, bars)
    out["bocpd"] = {"var0": float(np.nanvar(r))}
    if btc_r is not None:
        x = btc_r.reindex(d["date"]).to_numpy(float)
        ok = np.isfinite(x) & np.isfinite(r)
        beta = np.polyfit(x[ok], r[ok], 1)[0]
        resid = r[ok] - beta * x[ok]
        out["tv_beta"] = {"beta_2021": float(beta), "r": float(np.var(resid))}
    return out


def logmedian(vals: list[float]) -> float:
    return float(np.exp(np.median(np.log(vals))))


def derive(p: dict) -> dict:
    t, m = p["trend"], p["ms"]
    p["level"] = {"q": t["q_level"], "r": t["r"]}
    p["accel"] = {"q_level": t["q_level"], "q_vel": t["q_vel"], "q_acc": t["q_vel"] * 1e-3, "r": t["r"]}
    p["imm"] = {"r": t["r"], "q_level": t["q_level"], "q_vel_trend": t["q_vel"], "q_vel_chop": 10 * t["q_vel"],
                "turb_mult": 10.0, "p_stay": 0.995}
    p["pf"] = {"mu_calm": float(np.log(m["var_low"])), "mu_turb": float(np.log(m["var_high"])), "phi": 0.98,
               "sig_h": 0.15, "p_stay": 0.995, "n_particles": 500, "seed": C.SEED}
    if "tv_beta" in p:
        p["tv_beta"].update(q_alpha=p["tv_beta"]["r"] * 1e-6, q_beta=1e-6)
    return p


def main() -> int:
    t0 = time.time()
    btc = C.load("BTC")
    btc_r = btc.set_index("date")["close"].pipe(np.log).diff()
    out = {}
    for pair in C.PAIRS:
        out[pair] = fit_pair(pair, None if pair == "BTC" else btc_r)
        print(f"  {pair}: qualified {out[pair]['qualified']} "
              f"{ {k: v.get('converged') for k, v in out[pair].items() if isinstance(v, dict)} }", flush=True)
    quals = [p for p in C.ALTS if out[p]["qualified"]]
    for pair in C.PAIRS:
        p = out[pair]
        if not p["qualified"]:
            p["pooled_from"] = quals
            p["trend"] = {k: logmedian([out[q]["trend"][k] for q in quals]) for k in ("q_level", "q_vel", "r")}
            p["ms"] = {k: (logmedian([out[q]["ms"][k] for q in quals]) if k.startswith("var") else
                           float(np.median([out[q]["ms"][k] for q in quals]))) for k in ("var_low", "var_high", "p_ll", "p_hh")}
            p["bocpd"] = {"var0": logmedian([out[q]["bocpd"]["var0"] for q in quals])}
            p["tv_beta"] = {"r": logmedian([out[q]["tv_beta"]["r"] for q in quals]),
                            "beta_2021": float(np.median([out[q]["tv_beta"]["beta_2021"] for q in quals]))}
        for k in ("trend", "ms"):
            if not p[k].get("converged", True) and p["qualified"]:
                p[k + "_fit"] = p[k]
                p[k] = {**DEFAULTS[k], "fallback": True}
        derive(p)
    C.write_json(C.PARAMS, {"fit_range": ["2021-01-01", "2021-12-31"], "qualified": quals,
                            "wall_seconds": round(time.time() - t0), "pairs": out})
    print(f"params: qualified {quals}; {round(time.time() - t0)}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
