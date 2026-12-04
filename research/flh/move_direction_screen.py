"""058 move / direction screen (pre-registration research/flh/move_direction_screen.json). CPU, stored predictions only.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.flh.move_direction_screen
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from research.flh.direction_readout import _auc

HERE = Path(__file__).parent
RUNS = HERE / "runs"
PRE = json.loads((HERE / "move_direction_screen.json").read_text())
OUT = HERE / "matrices" / "move_direction_screen"
LABEL, H, COST_BP, DRAWS, SEED = "triple_barrier_atr", 48, 10.0, 1000, 59
PRIMARY = "8fb7dcd03e5d"
ROBUST = ["6422b6b6ff87", "8fb7dcd03e5d", "957721f5ed46"]


def _market(pairs) -> pd.DataFrame:
    from research.flh.inputs import load_inputs, load_labels

    out = []
    for pair in pairs:
        f, _ = load_inputs("raw8", pair)
        f = f[["date", "close"]].copy()
        f["date"] = pd.to_datetime(f["date"], utc=True)
        c = f["close"]
        f["fwd_ret"] = c.shift(-H) / c - 1
        m, s = c.rolling(20, min_periods=20).mean(), c.rolling(20, min_periods=20).std()
        f["bb_width"] = 4 * s / m
        lb = load_labels(LABEL, pair)
        lb["date"] = pd.to_datetime(lb["date"], utc=True)
        f = f.merge(lb[["date", "y", "rf"]], on="date", how="left")
        f["pair"] = pair
        out.append(f[["date", "pair", "fwd_ret", "bb_width", "y", "rf"]])
    return pd.concat(out, ignore_index=True)


def _preds(h: str) -> pd.DataFrame:
    parts = []
    for fd in sorted((RUNS / h / "folds").iterdir()):
        p = fd / "pred.parquet"
        if p.exists():
            x = pd.read_parquet(p)
            x["date"] = pd.to_datetime(x["date"], utc=True)
            x["fold"] = fd.name
            parts.append(x)
    x = pd.concat(parts, ignore_index=True)
    x["p_move"] = 1 - x["p_hold"]
    x["p_up_move"] = x["p_buy"] / (x["p_buy"] + x["p_sell"])
    return x[["date", "pair", "fold", "p_move", "p_up_move"]]


def _strata(x: pd.DataFrame) -> dict[str, pd.DataFrame]:
    q = lambda col: x[col] >= x.groupby("fold")[col].transform(lambda s: s.quantile(0.8))
    return {"S_move": x[q("p_move")], "S_width": x[q("bb_width")]}


def _tests(g: pd.DataFrame, score: str, draws: int = DRAWS) -> dict:
    g = g.dropna(subset=[score, "fwd_ret"]).reset_index(drop=True)
    s = g[score].to_numpy(float)
    pos = (g["fwd_ret"] > 0).to_numpy()
    net = 1e4 * g["fwd_ret"].to_numpy(float) - COST_BP
    rk = g.groupby("fold")[score].rank(pct=True).to_numpy()
    top, bot = rk > 2 / 3, rk <= 1 / 3
    def stat(ix):
        t, b = top[ix], bot[ix]
        return _auc(s[ix], pos[ix]), (net[ix][t].mean() - net[ix][b].mean()) if t.any() and b.any() else np.nan
    a, d = stat(np.arange(len(g)))
    day = g["date"].dt.floor("D").to_numpy()
    days, inv = np.unique(day, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    bounds = np.r_[0, np.cumsum(np.bincount(inv))]
    idx = [order[bounds[k]:bounds[k + 1]] for k in range(len(days))]
    rng = np.random.default_rng(SEED)
    A, D = [], []
    for _ in range(draws):
        ix = np.concatenate([idx[k] for k in rng.integers(0, len(days), len(days))])
        u, v = stat(ix)
        A.append(u); D.append(v)
    ci = lambda L: [round(float(np.nanpercentile(L, 2.5)), 4), round(float(np.nanpercentile(L, 97.5)), 4)]
    return {"n": int(len(g)), "auc": round(a, 4), "auc_ci": ci(A), "top_minus_bottom_bp": round(float(d), 2),
            "tmb_ci": ci(D), "pass": bool(ci(A)[0] > 0.5 and ci(D)[0] > 0)}


def _screen(x: pd.DataFrame, score: str, draws: int = DRAWS) -> dict:
    out = {}
    for sname, g in _strata(x).items():
        out[sname] = {era: _tests(e, score, draws) for era, e in g.groupby("era")}
        out[sname]["spearman_vs_p_move"] = {era: round(float(spearmanr(e[score], e["p_move"], nan_policy="omit")[0]), 3)
                                            for era, e in g.groupby("era")} if score == "p_up_move" else None
        out[sname]["spearman_vs_bb_width"] = {era: round(float(spearmanr(e[score], e["bb_width"], nan_policy="omit")[0]), 3)
                                              for era, e in g.groupby("era")} if score == "p_up_move" else None
    return out


def _trade_gate(x: pd.DataFrame, eras: dict) -> dict:
    t = pd.read_feather(STRAT / "research/indicator_voi/results/trades.feather")
    t["date"] = pd.to_datetime(t["t"], utc=True)
    t = t.merge(x[["date", "pair", "fold", "p_up_move"]], on=["date", "pair"], how="inner")
    t["era2"] = t["fold"].map(eras)
    out = {}
    rng = np.random.default_rng(SEED)
    for era, g in t.groupby("era2"):
        g = g.sort_values("date")
        bit = (g["p_up_move"] > 0.5).to_numpy()
        net = g["net5"].to_numpy(float)
        gain = net[bit].mean() - net.mean() if bit.any() else np.nan
        null = []
        for _ in range(1000):
            b = np.roll(bit, rng.integers(1, len(bit)))
            null.append(net[b].mean() - net.mean() if b.any() else np.nan)
        out[era] = {"trades": int(len(g)), "kept_share": round(float(bit.mean()), 3), "gain": round(float(gain), 3),
                    "null_p95": round(float(np.nanpercentile(null, 95)), 3)}
    return out


STRAT = HERE.parent.parent


def main() -> int:
    from research.flh.cells import load_matrix

    eras = json.loads((HERE / "preregistration.json").read_text())["default_eras"]
    m1 = {c.hash() for c in load_matrix(str(HERE / "matrices" / "m1.json")).cells}
    cells = {}
    for d in sorted(RUNS.iterdir()):
        cj = d / "cell.json"
        if d.name in m1 and cj.exists():
            c = json.loads(cj.read_text())
            if c["cell"]["label"] == LABEL:
                cells[d.name] = c
    mk = _market(cells[PRIMARY]["pairs"])

    def frame(p: pd.DataFrame) -> pd.DataFrame:
        x = p.merge(mk, on=["date", "pair"], how="inner")
        x = x[x["rf"].fillna(False).astype(bool) & x["y"].isin([0, 1, 2]) & x["fold"].isin(list(eras))]
        x["era"] = x["fold"].map(eras)
        return x.reset_index(drop=True)

    prim = frame(_preds(PRIMARY))
    # controls on the primary rows
    ctl = prim.copy()
    ctl["ctl_fwd"] = ctl["fwd_ret"]
    ctl["ctl_random"] = np.random.default_rng(5900).uniform(size=len(ctl))
    controls = {k: _screen(ctl, k) for k in ("ctl_fwd", "ctl_random")}
    cpass = lambda r: all(r[s][e]["pass"] for s in ("S_move", "S_width") for e in ("early", "late"))
    inst = cpass(controls["ctl_fwd"]) and not cpass(controls["ctl_random"])
    res = {"preregistration": "research/flh/move_direction_screen.json", "instrument_pass": inst,
           "controls": {k: {s: {e: v[s][e] for e in ("early", "late")} for s in ("S_move", "S_width")} for k, v in controls.items()}}
    if not inst:
        res["verdict"] = "INSTRUMENT_FAILED"
    else:
        p = _screen(prim, "p_up_move")
        res["primary"] = {"hash": PRIMARY, **p}
        ok = {s: all(p[s][e]["pass"] for e in ("early", "late")) for s in ("S_move", "S_width")}
        res["verdict"] = "PASS" if all(ok.values()) else "PARTIAL" if any(ok.values()) else "FAIL"
        res["strata_passing"] = [s for s, v in ok.items() if v]
        # robustness ensemble
        ens = None
        for h in ROBUST:
            q = _preds(h).rename(columns={"p_up_move": f"u_{h}", "p_move": f"m_{h}"})
            ens = q if ens is None else ens.merge(q.drop(columns="fold"), on=["date", "pair"], how="inner")
        ens["p_up_move"] = ens[[f"u_{h}" for h in ROBUST]].mean(axis=1)
        ens["p_move"] = ens[[f"m_{h}" for h in ROBUST]].mean(axis=1)
        res["robustness"] = _screen(frame(ens[["date", "pair", "fold", "p_move", "p_up_move"]]), "p_up_move")
        res["trade_gate_primary"] = _trade_gate(prim, eras)
        res["all_cells"] = {}
        for h, c in sorted(cells.items()):
            r = _screen(frame(_preds(h)), "p_up_move", draws=300)
            res["all_cells"][h] = {"inputs": c["cell"]["inputs"], "window": c["cell"]["window"], "arch": c["cell"]["arch"],
                                   "size": c["cell"]["size"], **r}
            print(h, c["cell"]["inputs"], c["cell"]["window"], c["cell"]["arch"], c["cell"]["size"],
                  {s: {e: (r[s][e]["auc"], r[s][e]["top_minus_bottom_bp"]) for e in ("early", "late")} for s in ("S_move", "S_width")},
                  flush=True)
    OUT.with_suffix(".json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    _md(res)
    print(res["verdict"])
    return 0


def _md(res: dict) -> None:
    f = lambda r: f"{r['auc']:.3f} [{r['auc_ci'][0]:.3f}, {r['auc_ci'][1]:.3f}] / {r['top_minus_bottom_bp']:+.1f} bp [{r['tmb_ci'][0]:+.1f}, {r['tmb_ci'][1]:+.1f}]{' ✓' if r['pass'] else ''}"
    L = ["# 058 move / direction screen", "", f"Pre-registration research/flh/move_direction_screen.json. **Verdict: {res['verdict']}**"
         f"{' (' + ', '.join(res.get('strata_passing', [])) + ')' if res.get('strata_passing') else ''}. "
         f"Instrument (ctl_fwd passes, ctl_random fails): {'PASS' if res['instrument_pass'] else 'FAIL'}.", "",
         "Cells: AUC of p(up|move) for fwd_ret > 0 [95% CI] / top − bottom tercile net (bp, 10 bp cost) [95% CI]. ✓ = both CIs clear.", ""]
    def block(title, r):
        L.extend([f"## {title}", "", "| stratum | early | late | Spearman vs p_move e/l | vs bb_width e/l |", "|---|---|---|---|---|"])
        for s in ("S_move", "S_width"):
            sp, sw = r[s].get("spearman_vs_p_move") or {}, r[s].get("spearman_vs_bb_width") or {}
            L.append(f"| {s} | {f(r[s]['early'])} | {f(r[s]['late'])} | {sp.get('early', '')}/{sp.get('late', '')} | "
                     f"{sw.get('early', '')}/{sw.get('late', '')} |")
        L.append("")
    for k, v in res["controls"].items():
        block(f"Control {k}", v)
    if "primary" in res:
        block(f"Primary cell {res['primary']['hash']} (raw8_xa W64 LSTM_RAW/m)", res["primary"])
        block("Robustness ensemble (raw8_xa W64 LSTM l/m, XLSTM m) — reported, not judged", res["robustness"])
        L.extend(["## Width-book trade gate, primary (keep p(up|move) > 0.5) — descriptive", "",
                  "| era | trades | kept | gain (net5/trade) | circular-shift p95 |", "|---|---|---|---|---|"])
        for e, v in res["trade_gate_primary"].items():
            L.append(f"| {e} | {v['trades']} | {v['kept_share']} | {v['gain']:+.2f} | {v['null_p95']:+.2f} |")
        L.extend(["", "## All 24 cells (300 draws) — descriptive", "",
                  "| inputs W | arch/size | S_move early | S_move late | S_width early | S_width late |", "|---|---|---|---|---|---|"])
        for h, r in sorted(res["all_cells"].items(), key=lambda kv: (kv[1]["inputs"], kv[1]["window"], kv[1]["arch"], kv[1]["size"])):
            g = lambda s, e: f"{r[s][e]['auc']:.3f} / {r[s][e]['top_minus_bottom_bp']:+.1f}{' ✓' if r[s][e]['pass'] else ''}"
            L.append(f"| {r['inputs']} W{r['window']} | {r['arch']}/{r['size']} | {g('S_move', 'early')} | {g('S_move', 'late')} | "
                     f"{g('S_width', 'early')} | {g('S_width', 'late')} |")
    OUT.with_suffix(".md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
