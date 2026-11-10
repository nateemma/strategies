"""047 T007: crossing-event bits on every panel row (candidates + trade signal bars), trade-level bits, fwd_ret(h),
the random control, aliases and eligibility. No P&L statistic is computed here.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.crossing_voi.events
"""
from __future__ import annotations

import hashlib
import sys
import time

import numpy as np
import pandas as pd

from research.crossing_voi import common as C
from research.crossing_voi import grammar as G
from research.indicator_screen import harvest as H

BAR = pd.Timedelta(minutes=C.BAR_MIN)


def crossings(g: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Up / down crossing indicator at each bar j (side(j-1) -> side(j)); needs finite g at j-1 and j."""
    up, dn = np.zeros(len(g), bool), np.zeros(len(g), bool)
    if len(g) < 2:
        return up, dn
    a, b = g[:-1], g[1:]
    fin = np.isfinite(a) & np.isfinite(b)
    up[1:] = fin & (a < 0) & (b >= 0)
    dn[1:] = fin & (a >= 0) & (b < 0)
    return up, dn


def window_ok(dates: pd.DatetimeIndex, invalid: np.ndarray, pos: np.ndarray, h: int) -> np.ndarray:
    """Bars pos..pos+h exist, are exactly h bars apart in time, and none is invalid."""
    n = len(dates)
    end = pos + h
    ok = (pos >= 0) & (end < n)
    ci = np.concatenate([[0], np.cumsum(invalid)])
    e = np.where(ok, end, 0)
    p = np.where(ok, pos, 0)
    ok &= (ci[e + 1] - ci[p]) == 0
    dv = dates.values
    ok &= (dv[e] - dv[p]) == np.timedelta64(h * C.BAR_MIN, "m")
    return ok


def fires(ind: np.ndarray, wok: np.ndarray, pos: np.ndarray, h: int) -> np.ndarray:
    """int8: 1 if a crossing at a bar in pos+1..pos+h, 0 if none, -1 if the window is not valid."""
    cu = np.cumsum(ind)
    out = np.full(len(pos), -1, np.int8)
    p = pos[wok]
    out[wok] = ((cu[p + h] - cu[p]) > 0).astype(np.int8)
    return out


def pair_frame(pair: str) -> pd.DataFrame:
    f = H.read_cache(pair, G.columns_needed(), C.CACHE)
    f["date"] = pd.to_datetime(f["date"], utc=True)
    return f


def trade_hash(tr: pd.DataFrame) -> str:
    s = "\n".join(f"{p}|{pd.Timestamp(o).isoformat()}|{v!r}" for p, o, v in
                  zip(tr["pair"], tr["open_date"], tr["profit_abs"].astype(float)))
    return hashlib.sha1(s.encode()).hexdigest()


def build(tr: pd.DataFrame):
    from research.indicator_voi.stage2 import Rows

    rows = Rows(tr)
    bits = {C.key(s, d, h): np.full(rows.n, -1, np.int8) for s in G.IDS for d in C.DIRS for h in C.HORIZONS}
    fwd = {h: np.full(rows.n, np.nan) for h in C.HORIZONS}
    cross_cat = {s: [] for s in G.IDS}
    alias_cand = {f"{s}~{a}|{b}": [] for s, (a, b) in G.ALIAS_CANDIDATES}
    for pair, d, ok, keep, start in rows.seg:
        f = pair_frame(pair)
        assert len(f) == len(d) and (pd.DatetimeIndex(f["date"]) == d).all(), pair
        sl = slice(start, start + len(keep))
        close = f["close"].to_numpy(float)
        inv_c = ~ok | ~np.isfinite(close)
        for h in C.HORIZONS:
            w = window_ok(d, inv_c, keep, h)
            v = np.full(len(keep), np.nan)
            v[w] = np.log(close[keep[w] + h] / close[keep[w]])
            fwd[h][sl] = v
        for s in G.IDS:
            g = G.series(f, s)
            up, dn = crossings(g)
            cross_cat[s].append(up)
            inv = ~ok | ~np.isfinite(g)
            for h in C.HORIZONS:
                w = window_ok(d, inv, keep, h)
                bits[C.key(s, "up", h)][sl] = fires(up, w, keep, h)
                bits[C.key(s, "down", h)][sl] = fires(dn, w, keep, h)
        for s, (a, b) in G.ALIAS_CANDIDATES:
            have = all(not isinstance(x, str) or x in f for x in (a, b))
            alias_cand[f"{s}~{a}|{b}"].append(crossings(G.gap(f, a, b))[0] if have else np.zeros(len(f), bool))
        print(f"  {pair}: {len(keep)} rows", flush=True)
    # random control (R8): per pair, the positive control's up base rate on candidate rows, per h
    rates = {}
    for h in C.HORIZONS:
        ref = bits[C.key(G.POSITIVE, "up", h)]
        rng = np.random.default_rng(C.RANDOM_SEED0 + h)
        u = rng.random(rows.n)
        out = np.full(rows.n, -1, np.int8)
        for i, (pair, *_rest) in enumerate(rows.seg):
            m = rows.pair == i
            okm = m & (ref >= 0)
            br = float(ref[okm & rows.cand].mean()) if (okm & rows.cand).any() else 0.0
            out[okm] = (u[okm] < br).astype(np.int8)
            rates.setdefault(str(h), {})[pair] = round(br, 6)
        bits[C.key(G.RANDOM, "up", h)] = out
    cross = {s: np.concatenate(v) for s, v in cross_cat.items()}
    return rows, bits, fwd, cross, {k: np.concatenate(v) if v else None for k, v in alias_cand.items()}, rates


def jaccard(a: np.ndarray, b: np.ndarray) -> float:
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else float("nan")


def main() -> int:
    t0 = time.time()
    tr = pd.read_feather(C.TRADES)
    rows, bits, fwd, cross, alias_cand, rates = build(tr)
    trow = rows.trade_row
    era = tr["era"].to_numpy()
    # aliases within the grammar (R5): a later series agreeing > 0.99 with an earlier one is excluded
    alias_of, pairs_j = {}, {}
    for i, a in enumerate(G.IDS):
        for b in G.IDS[i + 1:]:
            j = jaccard(cross[a], cross[b])
            if j > 0.5:
                pairs_j[f"{a}~{b}"] = round(j, 4)
            if j > C.ALIAS_AGREE and b not in alias_of:
                alias_of[b] = a
    cand = {k: (round(jaccard(cross[k.split("~")[0]], v), 4) if v is not None else None) for k, v in alias_cand.items()}
    # trade-level table
    td = {"tid": tr["tid"].to_numpy()}
    for k, v in bits.items():
        b = np.full(len(tr), -1, np.int8)
        b[trow >= 0] = v[trow[trow >= 0]]
        td[k] = b
    for h in C.HORIZONS:
        x = np.full(len(tr), np.nan)
        x[trow >= 0] = fwd[h][trow[trow >= 0]]
        td[f"fwd_{h}"] = x
    ev = pd.DataFrame(td)
    meta = {}
    for k in bits:
        s, d, h = k.split("|")
        b = ev[k].to_numpy()
        share = {e: round(float((b[era == e] >= 0).mean()), 4) for e in C.ERAS}
        mb = b[b >= 0]
        br = round(float(mb.mean()), 4) if len(mb) else None
        reason = None
        if s in alias_of:
            reason = f"alias:{alias_of[s]}"
        elif min(share.values()) < C.MIN_MATCHED:
            reason = "coverage"
        elif br is None or not (C.BASE_RATE_BOUNDS[0] <= br <= C.BASE_RATE_BOUNDS[1]):
            reason = "degenerate"
        cb = bits[k][rows.cand]
        meta[k] = {"series": s, "dir": d, "h": int(h), "family": G.BY_ID[s][1] if s in G.BY_ID else "ctl",
                   "matched_share": share, "base_rate": br,
                   "base_rate_candidates": round(float(cb[cb >= 0].mean()), 4) if (cb >= 0).any() else None,
                   "eligible": reason is None, "reason": reason}
    ev.to_feather(C.EVENTS)
    np.savez_compressed(C.EVENT_ROWS, **{k.replace("|", "__"): v for k, v in bits.items()})
    out = {"n_trades": len(tr), "trade_hash": trade_hash(tr), "n_rows": int(rows.n), "n_candidates": int(rows.cand.sum()),
           "trades_matched": round(float((trow >= 0).mean()), 6), "n_event_rows": len(meta),
           "n_eligible": sum(m["eligible"] for m in meta.values()),
           "reasons": pd.Series([m["reason"] for m in meta.values() if m["reason"]]).value_counts().to_dict(),
           "aliases": alias_of, "jaccard_over_0.5": pairs_j, "alias_candidates": cand,
           "random_rates": rates, "wall_seconds": round(time.time() - t0), "rows": meta}
    C.write_json(C.EVENTS_META, out)
    print(f"events: {len(meta)} rows, {out['n_eligible']} eligible, reasons {out['reasons']}, aliases {alias_of}, "
          f"{out['wall_seconds']}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
