"""047 T011: value of knowing each crossing -- raw and return-stratified gain vs their shift nulls; controls first.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.crossing_voi.stage1
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from research.crossing_voi import common as C
from research.crossing_voi import grammar as G
from research.crossing_voi import stats as T
from research.indicator_voi import stats as S


def prepare(tr: pd.DataFrame, ev: pd.DataFrame):
    return tr["era"].to_numpy(), tr["net5"].to_numpy(float), tr["net15"].to_numpy(float), tr["pair"].to_numpy()


def score(bit: np.ndarray, fwd: np.ndarray, era, net5, net15, u) -> dict:
    m = bit >= 0
    sel = {e: m & (era == e) for e in C.ERAS}
    nets = {e: net5[sel[e]] for e in C.ERAS}
    bs = {e: bit[sel[e]] for e in C.ERAS}
    terts = {e: T.strata(fwd[sel[e]]) for e in C.ERAS}
    d = S.choose_direction(nets[C.SELECT_ERA], bs[C.SELECT_ERA])
    raw_n, strat_n = T.nulls(nets, bs, terts, u, C.SELECT_ERA, C.CONFIRM)
    r = {"kept_side": int(d), "gain": {}, "gain15": {}, "sgain": {}, "p99_raw": {}, "p99_strat": {},
         "rank_raw": {}, "rank_strat": {}, "n": {}, "n_kept": {}}
    for e in C.ERAS:
        keep = bs[e] == d
        r["gain"][e] = round(S.gain(nets[e], keep), 4)
        r["gain15"][e] = round(S.gain(net15[sel[e]], keep), 4)
        r["n"][e], r["n_kept"][e] = int(len(keep)), int(keep.sum())
    for e in C.CONFIRM:
        keep = bs[e] == d
        r["sgain"][e] = round(T.stratified_gain(nets[e], keep, terts[e]), 4)
        r["p99_raw"][e] = round(float(np.nanpercentile(raw_n[e], C.P_STAGE1)), 4)
        r["p99_strat"][e] = round(float(np.nanpercentile(strat_n[e], C.P_STAGE1)), 4)
        r["rank_raw"][e] = round(S.percentile_rank(r["gain"][e], raw_n[e]), 4)
        r["rank_strat"][e] = round(S.percentile_rank(r["sgain"][e], strat_n[e]), 4)
    r["pass_raw"] = bool(all(r["gain"][e] > r["p99_raw"][e] for e in C.CONFIRM))
    r["pass"] = bool(r["pass_raw"] and all(np.isfinite(r["sgain"][e]) and r["sgain"][e] > r["p99_strat"][e]
                                           for e in C.CONFIRM))
    ranks = [r["rank_raw"][e] for e in C.CONFIRM] + [r["rank_strat"][e] for e in C.CONFIRM]
    r["stat"] = round(float(np.nanmin(ranks)), 4) if np.isfinite(ranks).any() else None
    r["mean_raw_gain"] = round(float(np.mean([r["gain"][e] for e in C.CONFIRM])), 4)
    return r


def chance(ev, tr, rates, era, net5, net15, u) -> dict:
    """R7 (analyze A2): 200 trade-level random draws at h = 16 at the per-pair candidate rates; pass rate."""
    ref = ev[C.key(G.POSITIVE, "up", C.CHANCE_H)].to_numpy()
    fwd = ev[f"fwd_{C.CHANCE_H}"].to_numpy()
    p = tr["pair"].map(rates[str(C.CHANCE_H)]).to_numpy(float)
    passes = 0
    for k in range(C.CHANCE_SEEDS):
        x = np.random.default_rng(C.CHANCE_SEED0 + k).random(len(tr))
        b = np.where(ref >= 0, (x < p).astype(np.int8), -1).astype(np.int8)
        passes += score(b, fwd, era, net5, net15, u)["pass"]
    return {"seeds": C.CHANCE_SEEDS, "passes": int(passes), "rate": passes / C.CHANCE_SEEDS}


def groups(keys: list[str], ev: pd.DataFrame) -> list[list[str]]:
    parent = {k: k for k in keys}

    def find(x):
        while parent[x] != x:
            x = parent[x]
        return x

    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            x, y = ev[a].to_numpy(), ev[b].to_numpy()
            m = (x >= 0) & (y >= 0)
            if m.sum() and (x[m] == y[m]).mean() > C.SURVIVOR_GROUP:
                parent[find(b)] = find(a)
    out = {}
    for k in keys:
        out.setdefault(find(k), []).append(k)
    return sorted(out.values(), key=lambda g: g[0])


def main() -> int:
    rc = C.refuse([C.EVENTS, C.EVENTS_META, C.INSTRUMENT])
    if rc:
        return rc
    ins = json.loads(C.INSTRUMENT.read_text())
    if not ins.get("ok_abe"):
        print("REFUSED: instrument checks (a, b, e) not OK")
        return 1
    tr, ev, meta = pd.read_feather(C.TRADES), pd.read_feather(C.EVENTS), json.loads(C.EVENTS_META.read_text())
    era, net5, net15, _ = prepare(tr, ev)
    u = S.shift_u(C.N_SHIFTS, C.SEED)
    sc = lambda k: score(ev[k].to_numpy(), ev[f"fwd_{k.split('|')[2]}"].to_numpy(), era, net5, net15, u)  # noqa: E731
    pos = {h: sc(C.key(G.POSITIVE, "up", h)) for h in (4, 16)}          # descriptive since the amendment
    f16 = ev["fwd_16"].to_numpy()
    ok16 = np.isfinite(f16)
    bfwd = np.where(ok16, (f16 > np.median(f16[ok16])).astype(np.int8), -1).astype(np.int8)
    ctl_fwd = score(bfwd, f16, era, net5, net15, u)
    rnd = {h: sc(C.key(G.RANDOM, "up", h)) for h in C.HORIZONS}
    c_ok = bool(ctl_fwd["pass_raw"])
    d_ok = not any(r["pass"] for r in rnd.values())
    ins["c_positive_control"] = {"ok": c_ok, "ctl_fwd_16": ctl_fwd,
                                 "ctl_bbmid_descriptive": {str(h): r for h, r in pos.items()}}
    ins["d_random_control"] = {"ok": bool(d_ok), **{str(h): r for h, r in rnd.items()}}
    ins["ok"] = bool(ins["ok_abe"] and c_ok and d_ok)
    C.write_json(C.INSTRUMENT, ins)
    print(f"controls: ctl_fwd raw pass {c_ok} (bbmid h4/h16 {[pos[h]['pass_raw'] for h in (4, 16)]}); "
          f"random pass {[rnd[h]['pass'] for h in C.HORIZONS]}", flush=True)
    if not ins["ok"]:
        C.write_json(C.STAGE1, {"instrument_ok": False, "rows": {}})
        print("INSTRUMENT_FAILED: no event table written")
        return 1
    rows = {}
    for k, m in meta["rows"].items():
        if m["series"] in (G.POSITIVE, G.RANDOM):
            continue
        rows[k] = sc(k) if m["eligible"] else {"excluded": m["reason"]}
    elig = [k for k, r in rows.items() if "excluded" not in r]
    surv = sorted([k for k in elig if rows[k]["pass"]], key=lambda k: (-rows[k]["stat"], -rows[k]["mean_raw_gain"], k))
    top = sorted(elig, key=lambda k: (-(rows[k]["stat"] or 0), -rows[k]["mean_raw_gain"], k))[:C.TOP_N]
    ch = chance(ev, tr, meta["random_rates"], era, net5, net15, u)
    out = {"instrument_ok": True, "n_rows": len(rows), "n_eligible": len(elig), "n_pass_raw": sum(rows[k]["pass_raw"] for k in elig),
           "n_survivors": len(surv), "survivors": surv, "selection_stage2": surv[:C.MAX_SURVIVORS], "top20": top,
           "groups": groups(surv, ev) if surv else [], "chance": {**ch, "expected_passes": round(ch["rate"] * len(elig), 2),
                                                                  "analytic_n_1e-4": round(len(elig) * 1e-4, 4)},
           "controls": {"positive": {"ctl_fwd_16": ctl_fwd, **{str(h): r for h, r in pos.items()}}, "random": rnd}, "rows": rows}
    C.write_json(C.STAGE1, out)
    print(f"stage 1: {len(elig)} eligible, {out['n_pass_raw']} pass raw, {len(surv)} survivors "
          f"(chance {out['chance']['expected_passes']}): {surv[:10]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
