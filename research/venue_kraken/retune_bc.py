"""073 A5 spaces b (take-profit) and c (maker entry) on frozen models, Kraken candles (preregistration_phaseA.json).

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.venue_kraken.retune_bc plans_b|select_b|confirm_b
    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.venue_kraken.retune_bc plans_c|select_c|confirm_c

Space a was not confirmed, so the current entry rule (krk_cs_aro: its thresholds, its sizer) is carried into b. The
current value of each space is an arm that already exists: b's 0.022 is krk_cs_aro itself; c's k = 0 (taker reference)
is the space-b locked book. New arms borrow krk_cs_aro's thresholds and models; only the params snapshot (b) or the
class (c) differs. Space c reads the THROUGH net of research/venue_kraken/maker.py (amendment 1: marketable entries pay
taker and are kept) against the current value's taker net.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from research.venue_kraken.retune import EARLY, FOLDS, HERE, SRC, STRAT, _trades

TP_B = {"tp30": 0.03, "tp40": 0.04}
CURRENT_TP = 0.022
MK_C = {"mk5": 5, "mk10": 10}
KRK = STRAT.parents[1] / "user_data" / "data" / "kraken_priced"


def _plan(tag: str, cls: str, tp: float) -> None:
    from evaluation.foldplan import derive

    sp = json.loads((FOLDS / f"plan_{SRC}.json").read_text())
    snap = json.loads((STRAT.parents[1] / sp["params_snapshot"]).read_text())
    snap["params"]["sell"]["cexit_take_profit"] = tp
    pf = HERE / f"params_{tag}.json"
    pf.write_text(json.dumps(snap, indent=1) + "\n")
    p = derive(sp, "NNNC", cls, f"krk_{tag}", model_source="NNNC_CS_ARO", class_prefix=cls, params_file=pf,
               run_id=f"krk_{tag}")
    assert not p["validation_errors"], p["validation_errors"]
    p["config"] = sp["config"]
    p["thresholds"] = sp["thresholds"]
    (FOLDS / f"plan_krk_{tag}.json").write_text(json.dumps(p, indent=2) + "\n")
    print(f"krk_{tag}", cls, "take_profit", tp)


def plans_b() -> None:
    for a, tp in TP_B.items():
        _plan(a, f"NNNC_CS_ARO_{a.upper()}", tp)


def _pct(t: pd.DataFrame, era: str, col: str = "net_taker") -> float:
    from research.venue_kraken.tiers import YEARS, with_tiers

    w = with_tiers(t)                         # tiers from the WHOLE given book (A1), then the half
    w = w[w.fold_id.isin(EARLY)] if era == "early" else w[~w.fold_id.isin(EARLY)]
    return round(100 * float(w[col].sum()) / 10000 / YEARS[era], 2)


def select_b() -> int:
    early = lambda rid: _pct(_trades(rid, EARLY), "early")
    rows = {a: early(f"krk_{a}") for a in TP_B}
    ref = early(SRC)
    best = max(rows, key=rows.get)
    doc = {"space": "b_take_profit", "carried_from_a": "current (space a not confirmed)", "values": TP_B,
           "current_value": CURRENT_TP, "early_pct_per_year_taker": rows, "current_early_pct_per_year_taker": ref,
           "selected": best, "replaces_current": rows[best] > ref}
    (HERE / "retune_b_selection.json").write_text(json.dumps(doc, indent=1) + "\n")
    print(json.dumps(doc, indent=1))
    return 0


def confirm_b() -> int:
    from research.wfilter.judge import trades

    sel = json.loads((HERE / "retune_b_selection.json").read_text())
    rows = {a: _pct(trades(f"krk_{a}"), "late") for a in TP_B}
    ref = _pct(trades(SRC), "late")
    best = sel["selected"]
    doc = sel | {"late_pct_per_year_taker": rows, "current_late_pct_per_year_taker": ref,
                 "confirmed": bool(sel["replaces_current"] and rows[best] > 0 and rows[best] > ref)}
    (HERE / "retune_b_verdict.json").write_text(json.dumps(doc, indent=1) + "\n")
    print(json.dumps(doc, indent=1))
    return 0


def _locked_b() -> tuple[str, float]:
    """(current-value tag for space c, its take-profit): the b winner only if CONFIRMED (space_rule)"""
    v = json.loads((HERE / "retune_b_verdict.json").read_text())
    if v["confirmed"]:
        return f"krk_{v['selected']}", TP_B[v["selected"]]
    return SRC, CURRENT_TP


def plans_c() -> None:
    _, tp = _locked_b()
    for a, k in MK_C.items():
        _plan(a, f"NNNC_CS_ARO_{a.upper()}", tp)


def _decimals(x: float) -> int:
    s = f"{x:.10f}".rstrip("0")
    return len(s.split(".")[1]) if "." in s else 0


def _audit_price(t: pd.DataFrame, k: float) -> float:
    """share of entries whose first-order price is the signal-bar close x (1 - k bp) (instrument check), allowing
    freqtrade's two backtest adjustments (optimize/backtesting.py, limit entries): price_to_precision (within one tick)
    and min(rate, entry candle high) -- a clamped entry is above the open, i.e. MARKETABLE (amendment 1: taker, kept;
    filled at the high = conservative). The tick is the exchange's price precision, inferred per pair as 10^-(most
    decimals among the arm's entry prices that are neither the candle open nor high, i.e. rounded limits); the candle
    data carries finer prices than the order book's tick, so it cannot be used.
    (Widened 2026-11-23 after the 1e-4-relative check refused krk_mk5 at 0.85, before any space-c net was read.)"""
    rows = []
    for p, od, r in zip(t.pair, pd.to_datetime(t.open_date, utc=True), t.entry_rate.astype(float)):
        d = pd.read_feather(KRK / f"{p.replace('/', '_')}-15m.feather", columns=["date", "open", "high", "close"])
        d["date"] = pd.to_datetime(d["date"], utc=True)
        d = d.set_index("date")
        sig = od - pd.Timedelta(minutes=15)
        if sig not in d.index or od not in d.index:
            rows.append((p, r, np.nan, np.nan, np.nan))
            continue
        rows.append((p, r, float(d.close[sig]) * (1 - k / 10_000), float(d.open[od]), float(d.high[od])))
    x = pd.DataFrame(rows, columns=["pair", "r", "want", "open", "high"])
    lim = x[~np.isclose(x.r, x.open, rtol=1e-12) & ~np.isclose(x.r, x.high, rtol=1e-12)]
    tick = {p: 10.0 ** -max(_decimals(v) for v in g.r) for p, g in lim.groupby("pair")}
    x["tick"] = x.pair.map(tick).fillna(0.0)
    ok = ((x.r - x.want).abs() <= 1.01 * x.tick) | ((x.want > x.high) & np.isclose(x.r, x.high, rtol=1e-9))
    return float(ok.mean())


def select_c() -> int:
    from research.venue_kraken.maker import arm_trades, summary

    ref_tag, tp = _locked_b()
    rows, audit = {}, {}
    for a, k in MK_C.items():
        t = arm_trades(f"krk_{a}")
        audit[a] = round(_audit_price(t.sample(min(len(t), 200), random_state=0), k), 4)
        if audit[a] < 0.99:
            raise SystemExit(f"REFUSED: krk_{a} entry prices are not close x (1 - {k} bp) ({audit[a]})")
        rows[a] = summary(f"krk_{a}")["early"]
    ref = _pct(_trades(ref_tag, EARLY), "early")
    best = max(rows, key=lambda a: rows[a]["pct_per_year_through"])
    doc = {"space": "c_maker_entry", "take_profit_locked": tp, "current": f"{ref_tag} (k = 0, taker)",
           "values_bp": MK_C, "price_audit_share": audit, "early": rows, "current_early_pct_per_year_taker": ref,
           "selected": best, "replaces_current": rows[best]["pct_per_year_through"] > ref}
    (HERE / "retune_c_selection.json").write_text(json.dumps(doc, indent=1) + "\n")
    print(json.dumps(doc, indent=1))
    return 0


def confirm_c() -> int:
    from research.venue_kraken.maker import summary
    from research.wfilter.judge import trades

    sel = json.loads((HERE / "retune_c_selection.json").read_text())
    ref_tag, _ = _locked_b()
    rows = {a: summary(f"krk_{a}")["late"] for a in MK_C}
    ref = _pct(trades(ref_tag), "late")
    best = sel["selected"]
    lb = rows[best]["pct_per_year_through"]
    doc = sel | {"late": rows, "current_late_pct_per_year_taker": ref,
                 "confirmed": bool(sel["replaces_current"] and lb > 0 and lb > ref)}
    (HERE / "retune_c_verdict.json").write_text(json.dumps(doc, indent=1) + "\n")
    print(json.dumps(doc, indent=1))
    return 0


if __name__ == "__main__":
    sys.path[:0] = [str(STRAT), str(STRAT / "evaluation"), str(STRAT / "NNNC")]
    {f.__name__: f for f in (plans_b, select_b, confirm_b, plans_c, select_c, confirm_c)}[sys.argv[1]]()
