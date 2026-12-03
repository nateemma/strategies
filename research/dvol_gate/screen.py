"""075: pre-registered DVOL gates and sizer splits on the width book's trades, with 051's rules and helpers.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.dvol_gate.screen

Refuses unless preregistration.json is committed and clean, and while a freqtrade job runs.
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from research.crossing_voi import stage1 as ST1
from research.crossing_voi.common import busy
from research.dvol_gate import common as C
from research.indicator_voi import stats as S
from research.indicator_voi.stage3 import score
from research.leak_oracle import common as LC
from research.nonlinear_noisy.tradeview import build as tradeview
from research.nonprice_gate.screen import gate_bit, row


def _sp(a, b) -> float:
    ok = np.isfinite(a) & np.isfinite(b)
    return round(float(pd.Series(a[ok]).corr(pd.Series(b[ok]), "spearman")), 3)


def main() -> int:
    bad = LC.refusals((), prereg=C.PREREG) + ([f"freqtrade job running: {busy()}"] if busy() else [])
    if bad:
        print("REFUSED:\n  " + "\n  ".join(bad))
        return 2
    pre = json.loads(C.PREREG.read_text())
    tr = pd.read_feather(C.TRADES)
    reg = pd.read_feather(C.REGIME).set_index("date")
    sig = pd.DatetimeIndex(pd.to_datetime(tr["t"], utc=True))
    at = reg.reindex(sig).reset_index(drop=True)
    q = tradeview(tr)
    era, net, fwd = tr["era"].to_numpy(), tr["net5"].to_numpy(float), tr["fwd_ret"].to_numpy(float)
    b25 = ((sig >= C.B25[0]) & (sig < C.B25[1]))
    u = S.shift_u(C.N_SHIFTS, C.SEED)

    med = pd.Series(fwd).groupby(era).transform("median").to_numpy()
    ctl_fwd = np.where(np.isfinite(fwd), (fwd > med).astype(np.int8), -1).astype(np.int8)
    ctl_rnd = (np.random.default_rng(5100).random(len(tr)) < 0.8).astype(np.int8)
    ctl = {"ctl_fwd": score(net, era, ctl_fwd, 1, u), "ctl_random": score(net, era, ctl_rnd, 1, u)}
    ok = bool(ctl["ctl_fwd"]["pass"] and not ctl["ctl_random"]["pass"])
    out = {"instrument": {"ok": ok, **ctl}, "n_trades": int(len(tr)), "b25_trades": int(b25.sum()),
           "b25_book_net_usdt": round(float(net[b25].sum()), 2)}
    if not ok:
        out["verdict"] = "INSTRUMENT_FAILED"
        C.write_json(C.RESULTS / "screen.json", out)
        print("INSTRUMENT_FAILED", {k: v["pass"] for k, v in ctl.items()})
        return 1

    atr, dd = q["btc_atr_pct_roll"].to_numpy(float), q["btc_drawdown_ratio"].to_numpy(float)
    base = {"B1_btc_atr_low": np.where(np.isfinite(atr), (atr < q.attrs["btc_atr_2021_median"]).astype(np.int8), -1),
            "B2_btc_no_drawdown": np.where(np.isfinite(dd), (dd >= 0.9).astype(np.int8), -1)}
    rows = {k: row(tr, b.astype(np.int8), u, b25) for k, b in base.items()}
    bar = max(max(r["gain"]["E0"] for r in rows.values()), float(pre["rules"]["price_only_bar"].split()[0]))

    rv = at["rv30"].to_numpy(float)
    for g, spec in pre["gates"].items():
        x = at[spec["column"]].to_numpy(float)
        bit = gate_bit(x, spec["cut_when"])
        opp = np.where(bit >= 0, 1 - bit, -1).astype(np.int8)
        r = rows[g] = row(tr, bit, u, b25)
        r["opposite_sign_descriptive"] = {k: score(net, era, opp, 1, u)[k] for k in ("gain", "null_p95", "pass")}
        r["redundancy"] = {"spearman_btc_atr": _sp(x, atr), "spearman_btc_dd": _sp(x, dd), "spearman_rv30": _sp(x, rv)}
        r["beats_bar_e0"] = bool(np.isfinite(r["gain"]["E0"]) and r["gain"]["E0"] > bar)
        r["candidate"] = bool(r["pass"] and not r["excluded"] and not r["false_alarm"]
                              and not r["months_2022"]["single_episode"] and r["beats_bar_e0"])
        if r["pass"]:
            e0 = (era == "E0") & np.isfinite(atr) & (bit >= 0)
            terc = pd.qcut(atr[e0], 3, labels=False)
            r["redundancy"]["e0_gain_by_btc_atr_tercile"] = [round(S.gain(net[e0][terc == k], bit[e0][terc == k] == 1), 3)
                                                             for k in range(3)]

    sizer = {}
    for c in C.RAW_COLS:
        z = at[f"{c}_z90"].to_numpy(float)
        b = np.where(np.isfinite(z), (z > 0).astype(np.int8), -1).astype(np.int8)
        sizer[c] = ST1.score(b, fwd, era, net, tr["net15"].to_numpy(float), u)
        sizer[c]["coverage"] = {e: round(float((b[era == e] >= 0).mean()), 4) for e in C.ERAS}

    cands = [g for g in pre["gates"] if rows[g]["candidate"]]
    out.update({"bar_e0_gain": round(bar, 4), "rows": rows, "sizer": sizer, "candidates": cands,
                "sizer_passes": [c for c, r in sizer.items() if r["pass"]],
                "chance_passes_expected": round(len(pre["gates"]) * 0.05 ** 3, 5),
                "verdict": "CANDIDATES" if cands else "NO_CANDIDATE"})
    C.write_json(C.RESULTS / "screen.json", out)
    print(f"screen: {out['verdict']} {cands}; pass {[g for g in pre['gates'] if rows[g]['pass']]}; "
          f"sizer {out['sizer_passes']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
