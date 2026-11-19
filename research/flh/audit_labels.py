"""058 label audit: is a "forward" label really forward, or does it carry the bar's present state?

Two measurements per label, on one pair:
1. structural (perturbation): bump bar k's candles; a pure forward label may change only at bars t in [k - H, k].
   Changes at t > k mean the label reads the past (an indicator, a mask, an ATR scale); `past_reach` = how far.
2. empirical: the AUC of each model input ALONE, at the bar itself, against the label (buy vs rest, and signal vs
   hold). A forward label should leave every single present-state input near .5; a large value means a model can
   score well on its own label without forecasting anything.
Writes research/flh/diagnosis/label_audit.{json,md}. Light (CPU); not a heavy job.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
# 034's price-path labels that 057 group B carded (not harness labels; audited through their own classes)
EXTRA = {"ls_bog": "NNNC_LS_BOG", "ls_fexp": "NNNC_LS_FEXP", "ls_fmae": "NNNC_LS_FMAE", "ls_lmf": "NNNC_LS_LMF",
         "ls_mmr": "NNNC_LS_MMR", "ls_qf": "NNNC_LS_QF", "ls_tb": "NNNC_LS_TB"}


def _perturb(entry, raw, pair, prov, ks=(3000, 4000, 5000), bump=0.05) -> dict:
    from research.flh.labels import compute

    y0, _ = compute(entry, raw, pair, prov)
    fwd, past, n_after = 0, 0, 0
    for k in ks:
        p = raw.copy()
        for c in ("open", "high", "low", "close"):
            p.loc[k, c] *= 1 + bump
        p.loc[k, "volume"] = p.loc[k, "volume"] * 2 + 1
        y1, _ = compute(entry, p, pair, prov)
        ch = np.flatnonzero(y0 != y1)
        if len(ch):
            fwd = max(fwd, int(k - ch.min()))
            after = ch[ch > k]
            n_after += len(after)
            if len(after):
                past = max(past, int(after.max() - k))
    return {"forward_reach": fwd, "past_reach": past, "changed_after_k": n_after}


def _single_input_auc(y: np.ndarray, X: pd.DataFrame, cols: list[str]) -> dict:
    from sklearn.metrics import roc_auc_score

    ok = y >= 0
    out = {}
    for tgt, t in (("buy_vs_rest", y[ok] == 2), ("signal_vs_hold", y[ok] != 1)):
        if t.all() or not t.any():
            out[tgt] = None
            continue
        best = (None, 0.5)
        for c in cols:
            v = X[c].to_numpy(float)[ok]
            f = np.isfinite(v)
            if f.sum() < 1000 or t[f].all() or not t[f].any():
                continue
            a = roc_auc_score(t[f], v[f])
            if abs(a - 0.5) > abs(best[1] - 0.5):
                best = (c, a)
        out[tgt] = {"input": best[0], "auc": round(float(best[1]), 4)}
    return out


def run(pair: str = "SOL/USDT", n_struct: int = 8000) -> dict:
    from research.flh.inputs import Provider, load_inputs
    from research.flh.labels import compute
    from research.flh.registry import LABELS, LabelEntry, _builtin_labels

    _builtin_labels()
    entries = dict(LABELS)
    for name, cls in EXTRA.items():
        entries[name] = LabelEntry(name, "class3", 48, strategy=cls)
    X, cols = load_inputs("aro24", pair)
    X["date"] = pd.to_datetime(X["date"], utc=True)
    rows = {}
    for name, e in entries.items():
        prov = Provider(e.strategy or "NNNC_A_Raw_Open")
        raw = prov.raw(pair)
        y, _ = compute(e, raw, pair, prov if e.strategy else None)
        lab = pd.DataFrame({"date": pd.to_datetime(raw["date"], utc=True), "y": y})
        m = X.merge(lab, on="date")
        shares = {k: round(float((m.y == v).mean()), 3) for k, v in (("sell", 0), ("hold", 1), ("buy", 2))}
        st = _perturb(e, raw.iloc[-n_struct:].reset_index(drop=True), pair, prov if e.strategy else None)
        rows[name] = {"provider": e.strategy, "shares": shares, **st,
                      "single_input": _single_input_auc(m.y.to_numpy(int), m, cols)}
        print(name, json.dumps(rows[name]), flush=True)
    d = HERE / "diagnosis"
    d.mkdir(exist_ok=True)
    (d / "label_audit.json").write_text(json.dumps({"pair": pair, "inputs": "aro24", "rows": rows}, indent=1) + "\n")
    f = lambda r, k: "n/a" if not r["single_input"].get(k) else f"{r['single_input'][k]['auc']:.3f} ({r['single_input'][k]['input']})"
    md = [f"# Label audit ({pair}, aro24 inputs)", "",
          "| label | past reach (bars) | bars changed after k | best single input: buy vs rest | signal vs hold | buy share |",
          "|---|---|---|---|---|---|"]
    md += [f"| {n} | {r['past_reach']} | {r['changed_after_k']} | {f(r, 'buy_vs_rest')} | {f(r, 'signal_vs_hold')} | "
           f"{r['shares']['buy']} |" for n, r in rows.items()]
    (d / "label_audit.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return rows


if __name__ == "__main__":
    run()
