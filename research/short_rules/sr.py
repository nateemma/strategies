"""117 a short's own label, guards and exits, with simple models (research/short_rules/preregistration.json)

    PYTHONPATH=.:evaluation:NNNC:utils ../../.venv/bin/python -m research.short_rules.sr check|verdict
"""
from __future__ import annotations

import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

from research.short_model import sm
from research.short_side import ss

OUT = Path(__file__).resolve().parent / "out"
STEP, STOP_SLIP, STAKE, N_PL = 16, 0.001, 900.0, 200
END = pd.Timestamp("2024-12-21")                                   # nothing opened from here on is simulated before the gate passes
LATE = pd.Timestamp("2026-09-07")
SEL = ("y22", "early")
YEARS = {"y22": 1.0, **ss.YEARS}
EXITS = {"T2S4": (.022, .04, 96), "T4S4": (.04, .04, 192), "T4S2": (.04, .02, 192), "T8S4": (.08, .04, 480), "ATR6": (6.0, 6.0, 96)}
GUARDS = ("ANY", "RALLY", "CALM", "HIGH", "CALM_HIGH", "LOW", "BTC_DOWN", "BTC_DOWN_HIGH")
MODELS = ("none", "label", "return")
TARGET, STOP, TIME = 0, 1, 2


# ---------------------------------------------------------------------------------------------------- trades

@njit(cache=True)
def _replay(o, h, l, e, tgt, stp, n):  # noqa: E741
    """short from o[e]: exit bar, price, reason"""
    up, dn = o[e] * (1 + stp), o[e] * (1 - tgt)
    for k in range(e, e + n):
        if h[k] >= up:
            return k, max(up, o[k]) * (1 + STOP_SLIP), STOP
        if l[k] <= dn:
            return k, dn, TARGET
    return e + n, o[e + n], TIME


@njit(cache=True)
def _replays(o, h, l, E, T, S, n):  # noqa: E741
    out = np.empty((len(E), 3))
    for i in range(len(E)):
        out[i, 0], out[i, 1], out[i, 2] = _replay(o, h, l, E[i], T[i], S[i], n)
    return out


@njit(cache=True)
def _book(pick, y, busy, era, ne):
    """one open short per coin; sum of returns and trades by era and coin"""
    s, c = np.zeros((ne, pick.shape[1])), np.zeros((ne, pick.shape[1]))
    for j in range(pick.shape[1]):
        free = 0
        for g in range(pick.shape[0]):
            if g >= free and pick[g, j] and era[g] >= 0:
                s[era[g], j] += y[g, j]
                c[era[g], j] += 1
                free = g + busy[g, j]
    return s, c


@lru_cache(maxsize=None)
def grid(until: pd.Timestamp = END) -> dict:
    """facts, guards and, for each exit, outcomes at every fourth hour; arrays are time x coin"""
    dates = ss.perp(ss.SYMS[0])[2]
    e = np.arange(98 * 96, len(dates) - 482, STEP)                  # entry bars at 00, 04 ... UTC, after 98 days of history
    e = e[dates[e] < until.to_datetime64()]
    t = pd.DatetimeIndex(dates[e])
    F = {s: sm.facts(s, e - 1) for s in ss.SYMS}
    G = guards(t, {s: ss.perp(s)[0] for s in ss.SYMS}, F, e)
    X = {}
    for name, (a, b, n) in EXITS.items():
        y, busy, hit, end = (np.zeros((len(e), len(ss.SYMS)), d) for d in (float, np.int64, float, "datetime64[ns]"))
        for j, s in enumerate(ss.SYMS):
            B = ss.perp(s)[0]
            scale = B.atr[e - 1] if name == "ATR6" else np.ones(len(e))
            r = _replays(B.open, B.high, B.low, e, a * scale, b * scale, n)
            k = r[:, 0].astype(int)
            d = pd.DataFrame({"pair": s, "open_date": t, "close_date": dates[k], "open_rate": B.open[e], "close_rate": r[:, 1], "stake": 1.0})
            y[:, j] = ss.price(d, "short").net3.to_numpy()
            busy[:, j] = np.ceil((k - e + 1) / STEP).astype(int)
            hit[:, j], end[:, j] = r[:, 2] == TARGET, dates[k] + ss.BAR.to_timedelta64()
        X[name] = {"y": y, "busy": busy, "hit": hit, "end": end}
    era = np.full(len(e), -1)
    for i, k in enumerate(("y22", "early", "late")):
        era[(t >= sm.CUT[k][0]) & (t < sm.CUT[k][1])] = i
    return {"t": t, "e": e, "F": np.stack([F[s].to_numpy(float) for s in ss.SYMS], axis=1), "G": G, "X": X, "era": era}


@lru_cache(maxsize=None)
def _btc() -> pd.Series:
    d = pd.read_feather(ss.D.OUT_DIR / "BTC_USDT-15m.feather")
    c = pd.Series(d.close.to_numpy(float), pd.to_datetime(d.date, utc=True).dt.tz_localize(None)).resample("1D").last()
    return (c < c.shift(90)).shift(1)                               # known from the day after its close


def guards(t: pd.DatetimeIndex, B: dict, F: dict, e: np.ndarray) -> dict:
    f = lambda c: pd.DataFrame({s: F[s][c].to_numpy() for s in F}, t)  # noqa: E731
    # the coin's own last 90 days on the same clock (540 readings, this one included)
    look = np.arange(e[0] - 539 * STEP, e[-1] + 1, STEP) - 1
    look = look[look >= 0]
    rank = {}
    for c in ("atr", "from_low"):
        full = pd.DataFrame({s: (B[s].atr if c == "atr" else (lambda q: (q - q.rolling(672).min()).to_numpy())(pd.Series(np.log(B[s].close))))[look] for s in F})
        if c == "atr":
            full = full.where(full > 0)
        rank[c] = full.rolling(540, min_periods=360).rank(pct=True).iloc[-len(e):].to_numpy()
    calm, high = rank["atr"] <= .5, rank["from_low"] > 2 / 3
    down = np.repeat(_btc().reindex(t.normalize()).fillna(False).to_numpy(bool)[:, None], len(F), axis=1)
    G = {"ANY": np.ones_like(calm), "RALLY": (f("guard") > -ss.GUARD).to_numpy() & (f("width") > ss.WIDTH).to_numpy(), "CALM": calm, "HIGH": high,
         "CALM_HIGH": calm & high, "LOW": (rank["from_low"] <= .1) & (f("r24h") < 0).to_numpy(), "BTC_DOWN": down, "BTC_DOWN_HIGH": down & high}
    assert tuple(G) == GUARDS
    return G


# ---------------------------------------------------------------------------------------------------- models and picks

def _score(D: dict, end: np.ndarray, target: np.ndarray, gs: tuple = GUARDS, start: str = "2022-01-01") -> dict:
    """{guard: picks}; one model per exit and target, refitted quarterly on trades closed before the quarter"""
    T, C, nf = D["F"].shape
    A, y, E = D["F"].reshape(-1, nf), target.ravel(), end.ravel()
    t = np.repeat(D["t"].to_numpy(), C)
    out = {g: np.zeros(T * C, bool) for g in gs}
    for q in pd.date_range(start, D["t"][-1], freq="QS"):
        te = np.flatnonzero((t >= q.to_datetime64()) & (t < (q + pd.DateOffset(months=3)).to_datetime64()))
        past = E < q.to_datetime64()
        cut = pd.Series(t[past]).quantile(1 - sm.HELD).to_datetime64()
        fit, held = np.flatnonzero(past & (E < cut)), np.flatnonzero(past & (t >= cut))
        f = sm._fit(A[fit], y[fit], 200)
        sh, st = f(A[held]), f(A[te])
        for g in gs:
            m = D["G"][g].ravel()
            if m[held].sum() >= 50:
                out[g][te] = m[te] & (st > np.quantile(sh[m[held]], 1 - sm.TOP))
    return {g: v.reshape(T, C) for g, v in out.items()}


def picks(D: dict, X: dict, models: tuple = MODELS) -> dict:
    P = {}
    for x, o in X.items():
        S = {"none": D["G"]} | {m: _score(D, o["end"], o["hit"] if m == "label" else o["y"]) for m in models if m != "none"}
        P |= {(g, x, m): S[m][g] for m in models for g in GUARDS}
    return P


def _yr(s: np.ndarray, eras: tuple = SEL) -> np.ndarray:
    return np.array([100 * STAKE / ss.WALLET * s[i].sum() / YEARS[e] for i, e in enumerate(eras)])


def search(D: dict, P: dict, X: dict) -> dict:
    """every version's result on 2022 and early"""
    R = {}
    for k, p in P.items():
        o = X[k[1]]
        s, c = _book(p, o["y"], o["busy"], np.where(D["era"] < 2, D["era"], -1), 2)
        R[k] = (_yr(s), c.sum(axis=1), s)
    return R


def best(R: dict) -> tuple:
    ok = {k: v[0].min() for k, v in R.items() if v[1].min() >= 50}
    k = max(ok, key=ok.get)
    return k, ok[k]


def shifted(D: dict, P: dict, rng: np.random.Generator) -> dict:
    """all choices moved in time by whole days inside each era, coins together"""
    idx = np.arange(len(D["era"]))
    for i in np.unique(D["era"][D["era"] >= 0]):
        w = np.flatnonzero(D["era"] == i)
        n = len(w) // 6
        idx[w] = np.roll(w, 6 * int(rng.integers(max(5, n // 20), n - max(5, n // 20))))
    return {k: p[idx] for k, p in P.items()}


def gate(D: dict, P: dict, X: dict, n: int = N_PL) -> dict:
    R = search(D, P, X)
    k, v = best(R)
    pl = [best(search(D, shifted(D, P, np.random.default_rng([117, i])), X))[1] for i in range(n)]
    yr, cnt, s = R[k]
    rest = _yr(np.delete(s, int(s.sum(axis=0).argmax()), axis=1))
    c = {"a_earns": bool(v > 0), "b_beats_random_searches": bool((np.array(pl) < v).mean() >= .9), "c_without_best_coin": bool(rest.min() > 0)}
    return {"chosen": list(k), "yr_pct": dict(zip(SEL, yr.round(2))), "trades": dict(zip(SEL, cnt.astype(int).tolist())), "without_best_coin": dict(zip(SEL, rest.round(2))),
            "best_coin": ss.SYMS[int(s.sum(axis=0).argmax())], "random_searches_beaten_pct": round(100 * float((np.array(pl) < v).mean()), 1),
            "random_best_10_50_90": [round(float(q), 2) for q in np.quantile(pl, [.1, .5, .9])], "conditions": c, "pass": all(c.values())}


# ---------------------------------------------------------------------------------------------------- checks

def _shuffle(D: dict, seed: int, edge: float) -> dict:
    """outcomes of whole days dealt to other days (coins together), centred on zero, plus a planted gain on CALM_HIGH"""
    n = len(D["era"]) // 6 * 6
    p = np.random.default_rng(seed).permutation(n // 6)
    i = np.r_[(p[:, None] * 6 + np.arange(6)).ravel(), np.arange(n, len(D["era"]))]
    X = {}
    for x, o in D["X"].items():
        y = o["y"][i]
        y = y - y.mean() + edge * D["G"]["CALM_HIGH"]
        X[x] = {"y": y, "busy": o["busy"][i], "hit": (y > np.quantile(y, 1 - o["hit"].mean())).astype(float),
                "end": D["t"].to_numpy()[:, None] + (o["end"] - D["t"].to_numpy()[:, None])[i]}
    return X


def _plain(B, e: int, a: float, b: float, n: int) -> tuple:
    for k in range(e, e + n):
        if B.high[k] / B.open[e] - 1 >= b:
            return k, STOP
        if 1 - B.low[k] / B.open[e] >= a:
            return k, TARGET
    return e + n, TIME


def check() -> int:
    D, rng = grid(), np.random.default_rng(1)
    out: dict = {"106_instrument": json.loads((ss.OUT / "instrument.json").read_text())["pass"], "rows": len(D["t"]), "first": str(D["t"][0]), "last": str(D["t"][-1])}
    out["replay_same"] = {}
    for name, (a, b, n) in EXITS.items():
        same = 0
        for _ in range(400):
            s = ss.SYMS[int(rng.integers(len(ss.SYMS)))]
            B, e = ss.perp(s)[0], int(rng.choice(D["e"]))
            z = B.atr[e - 1] if name == "ATR6" else 1.0
            k, _, w = _replay(B.open, B.high, B.low, e, a * z, b * z, n)
            same += (k, w) == _plain(B, e, a * z, b * z, n)
        out["replay_same"][name] = same / 400
    bad = 0
    for d in ("2022-05-10", "2023-06-01", "2024-09-17"):            # the same row, with everything after it overwritten
        g = int(np.searchsorted(D["t"], pd.Timestamp(d)))
        e = D["e"][:g + 1]
        cut = {}
        for s in ss.SYMS:
            B = ss.perp(s)[0]
            cut[s] = type(B)(*(np.where(np.arange(len(B.close)) < e[-1], getattr(B, c), 1e9) for c in ("open", "high", "low", "close")), atr=np.where(np.arange(len(B.close)) < e[-1], B.atr, 1e9), rvol=B.rvol, gm=B.gm)
        H = guards(D["t"][:g + 1], cut, {s: sm.facts(s, e - 1) for s in ss.SYMS}, e)
        bad += sum(int((H[k][-1] != D["G"][k][g]).sum()) for k in GUARDS)
    out["guards_using_later_data"] = bad
    out["guard_share"] = {k: round(float(v.mean()), 3) for k, v in D["G"].items()}
    none = {(g, x, "none"): D["G"][g] for g in GUARDS for x in EXITS}
    out["null_passes_of_20"] = sum(gate(D, none, _shuffle(D, i, 0.0), 100)["pass"] for i in range(20))
    p = gate(D, none, _shuffle(D, 100, .007), 100)
    out["planted_no_model"] = {k: p[k] for k in ("chosen", "random_searches_beaten_pct", "pass")}
    for key, edge in (("planted_all", .007), ("nothing_all", 0.0)):
        X = _shuffle(D, 200, edge)
        p = gate(D, picks(D, X), X, 100)
        out[key] = {k: p[k] for k in ("chosen", "random_searches_beaten_pct", "pass")}
    out["pass"] = bool(out["106_instrument"] and min(out["replay_same"].values()) >= .995 and bad == 0 and out["null_passes_of_20"] <= 5
                       and out["planted_no_model"]["pass"] and out["planted_all"]["pass"] and not out["nothing_all"]["pass"])
    (OUT / "instrument.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
    print(json.dumps(out, indent=1, default=str))
    return 0 if out["pass"] else 1


# ---------------------------------------------------------------------------------------------------- verdict

def _spread(R: dict) -> dict:
    """share of the spread between versions that each choice explains, on the worse-of-the-two result"""
    d = pd.DataFrame([(*k, v[0].min(), *v[0]) for k, v in R.items()], columns=["guard", "exit", "model", "worst", *SEL])
    tot = ((d.worst - d.worst.mean()) ** 2).sum()
    out = {"share_of_spread_pct": {c: round(100 * float((d.groupby(c).worst.transform("mean") - d.worst.mean()).pow(2).sum() / tot), 1) for c in ("guard", "exit", "model")}}
    return out | {f"mean_by_{c}": d.groupby(c)[[*SEL]].mean().round(2).T.to_dict() for c in ("guard", "exit", "model")}


def _late(k: tuple) -> dict:
    """the one reading of the late half, for the chosen version only"""
    from research.cash_hurdle.cash import add_floor

    D = grid(LATE)
    g, x, m = k
    o = D["X"][x]
    p = D["G"][g] if m == "none" else _score(D, o["end"], o["hit"] if m == "label" else o["y"], (g,))[g]
    eras = ("y22", "early", "late")

    def run(q: np.ndarray) -> tuple:
        s, c = _book(q, o["y"], o["busy"], D["era"], 3)
        return _yr(s, eras), c.sum(axis=1), s
    yr, cnt, s = run(p)
    pl = np.array([run(shifted(D, {0: p}, np.random.default_rng([1170, i]))[0])[0][2] for i in range(N_PL)])
    rest = _yr(np.delete(s, int(s[2].argmax()), axis=1), eras)
    long22 = {i: ss._pct(ss._long(i))["y22"] for i in (1, 2)}
    c = {"earns": bool(yr[2] > 0), "beats_random": bool((pl < yr[2]).mean() >= .9), "without_best_coin": bool(rest[2] > 0), "helps_2022": bool(yr[0] > 0)}
    return {"yr_pct": dict(zip(eras, yr.round(2))), "trades": dict(zip(eras, cnt.astype(int).tolist())), "random_beaten_pct": round(100 * float((pl < yr[2]).mean()), 1),
            "random_10_50_90": np.quantile(pl, [.1, .5, .9]).round(2).tolist(), "without_best_coin": dict(zip(eras, rest.round(2))), "by_coin_late_pct": dict(zip(ss.SYMS, (100 * STAKE / ss.WALLET * s[2]).round(2))),
            "same_without_model": dict(zip(eras, run(D["G"][g])[0].round(2))), "long_book_2022": long22, "with_long_book_2022": {i: round(v + float(yr[0]), 2) for i, v in long22.items()},
            "cash_floor": add_floor({"early": float(yr[1]), "late": float(yr[2])}, basis="%/yr of 10,000"), "conditions": c,
            "verdict": "EDGE" if all(c.values()) else "LEANS" if c["earns"] else "NO_EDGE"}


def verdict() -> int:
    if not json.loads((OUT / "instrument.json").read_text())["pass"]:
        print("REFUSED: instrument failed -- no result read")
        return 1
    D = grid()
    P = picks(D, D["X"])
    R = search(D, P, D["X"])
    res: dict = {"basis": "%/yr of a 10,000 wallet, 900 a short, one per coin; Binance USD-M, taker 0.05 % + 3 bp per side, stops 10 bp worse, funding", "gate": gate(D, P, D["X"])}
    res["spread"] = _spread(R)
    res["versions_earning_in_both"] = sum(v[0].min() > 0 and v[1].min() >= 50 for v in R.values())
    res["grid"] = {"/".join(k): {**dict(zip(SEL, v[0].round(2))), "trades": v[1].astype(int).tolist()} for k, v in sorted(R.items(), key=lambda a: -a[1][0].min())}
    res["late"] = _late(tuple(res["gate"]["chosen"])) if res["gate"]["pass"] else None
    res["verdict"] = res["late"]["verdict"] if res["late"] else "NOT_SELECTED"
    (OUT / "verdict.json").write_text(json.dumps(res, indent=1, default=str) + "\n")
    print(json.dumps({**res, "grid": dict(list(res["grid"].items())[:15])}, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit({"check": check, "verdict": verdict}[sys.argv[1]]())
