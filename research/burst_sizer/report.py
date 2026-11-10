"""046 T016: research/burst_sizer/report.md from verdict.json, instrument.json and the arm records.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.burst_sizer.report
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from research.burst_sizer import common as C

OUT = C.HERE / f"report{C.SUFFIX}.md"
SLIP15 = 15e-4


def _trades(run_id: str) -> pd.DataFrame:
    from research.burst_sizer.instrument import trades

    return trades(run_id)


def _half(fid: str) -> str:
    return "early" if fid in C.EARLY else "late" if fid in C.LATE else "E0"


def _cache_values(df: pd.DataFrame, col: str) -> np.ndarray:
    from research.indicator_screen import harvest as H

    out = np.full(len(df), np.nan)
    t = pd.to_datetime(df["open_date"], utc=True) - pd.Timedelta(minutes=C.BAR_MIN)
    for pair, idx in df.groupby("pair").indices.items():
        c = H.read_cache(pair, [col])
        pos = pd.DatetimeIndex(pd.to_datetime(c["date"], utc=True)).get_indexer(pd.DatetimeIndex(t.iloc[idx]))
        out[idx] = np.where(pos >= 0, c[col].to_numpy(float)[np.maximum(pos, 0)], np.nan)
    return out


def arm_table(base: str, ref: pd.DataFrame | None) -> list[dict]:
    run_id = C.R(base)
    df = _trades(run_id)
    if df.empty:
        return []
    tag = df["enter_tag"].astype(str)
    if base in ("w_free", "w_free_y22"):      # untagged controls: the 037-cache flag (the offline split)
        from research.burst_sizer.shares import flags

        df["burst"] = flags(df)
    else:
        df["burst"] = tag.str.endswith(":burst")
    df["net15"] = df["profit_abs"] - 2 * SLIP15 * df["stake_amount"]
    df["h"] = df["fold_id"].map(_half) if not base.endswith("_y22") else "E0"
    rows = []
    for h, g in df.groupby("h"):
        b, c = g[g.burst], g[~g.burst]
        r = {"arm": run_id, "half": h, "trades": len(g), "profit_abs": round(g.profit_abs.sum(), 2),
             "net15": round(g.net15.sum(), 2), "burst_share": round(g.burst.mean(), 3),
             "burst_per_trade": round(b.profit_abs.mean(), 2) if len(b) else None,
             "calm_per_trade": round(c.profit_abs.mean(), 2) if len(c) else None,
             "burst_ret_bp": round(1e4 * b.profit_ratio.mean(), 1) if len(b) else None,
             "calm_ret_bp": round(1e4 * c.profit_ratio.mean(), 1) if len(c) else None,
             "stake_ratio_burst_calm": round(b.stake_amount.mean() / c.stake_amount.mean(), 3) if len(b) and len(c) else None}
        if ref is not None and not ref.empty:
            rr = ref[ref["fold_id"].map(_half) == h] if not base.endswith("_y22") else ref
            r["mean_stake_vs_ref"] = round(g.stake_amount.mean() / rr.stake_amount.mean(), 4) if len(rr) else None
            m = g.merge(rr[["pair", "open_date", "stake_amount"]], on=["pair", "open_date"], suffixes=("", "_ref"))
            if len(m) and base in ("bs_free", "bs_placebo", "bs_free_y22"):
                mb = m[m.burst]
                r["burst_matched"] = len(mb)
                r["burst_realised_mult"] = round(float((mb.stake_amount / mb.stake_amount_ref).mean()), 3) if len(mb) else None
        rows.append(r)
    return rows


def main() -> int:
    if not C.VERDICT.exists():
        print("REFUSED: run research.burst_sizer.judge first")
        return 2
    v, ins = json.loads(C.VERDICT.read_text()), json.loads(C.INSTRUMENT.read_text())
    sh = json.loads(C.SHARES.read_text())
    L = []
    w = L.append
    w("# 046 dymi_period burst sizer on the w_free width book — report\n")
    w(f"Rule: `preregistration.json` (commit `{v.get('rule_commit', '')[:8]}`), committed before any arm ran. "
      "PROVISIONAL: one era plus descriptive E0; the late half is not blind (045). Nothing is adopted.\n")
    w(f"## Verdict: **{v['verdict']}**" + (f" — {'; '.join(v['why'])}" if v.get("why") else "") + "\n")
    w("## Instrument\n")
    for k, x in ins.items():
        if isinstance(x, dict):
            w(f"- **{k}**: {'OK' if x.get('ok') else 'FAILED'} — `{json.dumps({a: b for a, b in x.items() if a != 'ok'}, default=str)[:400]}`")
    w("")
    if v["verdict"] == "INSTRUMENT_FAILED":
        OUT.write_text("\n".join(L) + "\n")
        print(f"written: {OUT}")
        return 0
    m, p = v["bs_free"], v["bs_placebo"]
    w("## Sizer vs w_free (15 folds)\n")
    w("| arm | pp | control pp | early gain | late gain | paired | delta pp | p | Sharpe | maxDD |")
    w("|---|---|---|---|---|---|---|---|---|---|")
    for x in (m, p) + ((v["exploratory"]["bs_cs_free_vs_cs_free"],) if "exploratory" in v else ()):
        rk = x.get("risk", {})
        w(f"| {x['arm']} vs {x['control']} | {x['arm_pp']:.2f} | {x['ctl_pp']:.2f} | {x['early_gain_pp']:+.2f} | "
          f"{x['late_gain_pp']:+.2f} | {x['paired']['verdict']} | {x['paired']['delta_pp']:+.2f} | {x['paired']['p']} | "
          f"{rk.get('verdict_sharpe')} | {rk.get('verdict_maxdd')} |")
    e0 = v["e0"]
    w(f"\nE0 (2022, Y22 book): bs_free_y22 {e0.get('bs_free_y22_pp')} pp vs w_free_y22 {e0.get('w_free_y22_pp')} pp, "
      f"delta {e0.get('delta_pp')} (trades {e0.get('trades')}).\n")
    w("## Per arm and half\n")
    ref, ref_y22 = _trades(C.R("w_free")), _trades(C.R("w_free_y22"))
    rows = []
    for base in ("w_free", "bs_free", "bs_placebo") + (() if C.VARIANT else ("bs_cs_free",)) + ("w_free_y22", "bs_free_y22"):
        rows += arm_table(base, ref_y22 if base.endswith("_y22") else ref)
    cols = ["arm", "half", "trades", "profit_abs", "net15", "burst_share", "burst_per_trade", "calm_per_trade",
            "burst_ret_bp", "calm_ret_bp", "stake_ratio_burst_calm", "mean_stake_vs_ref", "burst_realised_mult"]
    w("| " + " | ".join(cols) + " |")
    w("|" + "---|" * len(cols))
    for r in rows:
        w("| " + " | ".join("–" if r.get(c) is None else str(r.get(c)) for c in cols) + " |")
    w("\n`burst/calm` on w_free and w_free_y22 come from the 037 cache flag (those arms carry no burst tag), so the "
      "control's columns show the offline split. `burst_realised_mult` = mean of the burst trades' stake ÷ w_free's "
      "stake on the same trade (intended 2/(1+s) ≈ 1.58). `*_ret_bp` = mean profit ratio per trade (bp): the "
      "per-stake view, since the liquidity cap already gives burst trades ~1.2-1.3x the stake on w_free.\n")
    # orthogonality on the control's trades
    wf = ref.copy()
    from research.burst_sizer.shares import flags

    wf["burst"] = flags(wf)
    wf["atr_pct_roll"] = _cache_values(wf, "base:atr_pct_roll")
    cs = _trades("cs_free")
    ag = wf.merge(cs.assign(agree=cs["enter_tag"].astype(str).str.contains(":agree"))[["pair", "open_date", "agree"]],
                  on=["pair", "open_date"], how="inner")
    rho_atr = wf[["burst", "atr_pct_roll"]].corr(method="spearman").iloc[0, 1]
    rho_ag = ag[["burst", "agree"]].astype(float).corr(method="spearman").iloc[0, 1]
    w("## Orthogonality (w_free's trades)\n")
    w(f"- Spearman(burst, atr_pct_roll) = {rho_atr:+.3f} (n {wf['atr_pct_roll'].notna().sum()})")
    w(f"- Spearman(burst, ARO agree) = {rho_ag:+.3f} (n {len(ag)} trades matched to cs_free)\n")
    w("## Shares\n")
    w(f"Expanding burst share per fold: {', '.join(f'{x:.3f}' for x in sh['BURST_SHARES'].values())}; pooled w_free "
      f"{sh['pooled_wf_share']}; E0 fixed {C.E0_SHARE_FIXED}.\n")
    w("## Caveats\n")
    w("- Costs are the backtest fee + liquidity cap; 15 bp/side is shown as net15. The 036 cost model is not open.")
    w("- E0 runs on Y22 weights trained after 2022 (exits use them); the width-book entries and the burst are model-free.")
    w("- The late half is not blind: 045 read the offline split on these trades.")
    OUT.write_text("\n".join(L) + "\n")
    print(f"written: {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
