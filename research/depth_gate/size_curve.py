"""053 venue question: binance.us round-trip cost vs stake size, from the recorded top-20 books. Descriptive.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.depth_gate.size_curve

Round trip = buy-walk + sell-walk vs mid, per scheduled snapshot; where the top 20 levels run out, the remainder
fills at the last level (a lower bound). Weighted by w_free trade counts per pair. -> results/size_curve.json
"""
import gzip
import json
import numpy as np, pandas as pd
from research.depth_gate import common as C
from research.live_pnl.depth import walk_cost_bps
SIZES = (150, 300, 1000, 2500, 5000, 10000, 25000, 50000)
rows = []
for i, f in enumerate(sorted(C.LIVE.glob("depth-*.jsonl.gz"))):
    with gzip.open(f, "rt") as fh:
        for line in fh:
            d = json.loads(line)
            if d.get("trigger") != "schedule" or d.get("depth_missing") or not d.get("bids") or not d.get("asks"):
                continue
            b, a = d["bids"], d["asks"]; mid = float(d.get("mid") or (b[0][0] + a[0][0]) / 2)
            for s in SIZES:
                cb, eb = walk_cost_bps(a, mid, s, "buy"); cs, es = walk_cost_bps(b, mid, s, "sell")
                rows.append((d["pair"].replace("/", "")[:-4], s, cb + cs, eb or es))
r = pd.DataFrame(rows, columns=["pair", "size", "rt", "ext"])
t = pd.read_feather(C.STRAT / "research" / "bear_anatomy" / "trades_anatomy.feather")
pc = [c for c in t.columns if "pair" in c][0]
w = t[pc].str.split("/").str[0].value_counts(normalize=True)
med = r.groupby(["pair", "size"]).rt.median().unstack()
ext = r.groupby(["pair", "size"]).ext.mean().unstack()
print("median round-trip bps (lower bound where book runs out)"); print(med.round(1).to_string())
print("share of snapshots where top-20 book runs out"); print(ext.round(2).to_string())
print("trade weights", w.round(3).to_dict())
mix = med.mul(w.reindex(med.index).fillna(0), axis=0).sum()
print("trade-weighted RT bps by size", mix.round(1).to_dict())
(C.RESULTS / "size_curve.json").write_text(json.dumps({
    "median_rt_bps": {p: {str(k): round(v, 1) for k, v in row.items()} for p, row in med.iterrows()},
    "book_runs_out_share": {p: {str(k): round(v, 2) for k, v in row.items()} for p, row in ext.iterrows()},
    "trade_weights": w.round(3).to_dict(),
    "trade_weighted_rt_bps": {str(k): round(v, 1) for k, v in mix.items()}}, indent=1) + "\n")
