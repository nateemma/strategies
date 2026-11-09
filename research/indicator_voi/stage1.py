"""045 T010: stage 1 -- the value of knowing each column's 24-bar change, against its own shift null.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.indicator_voi.stage1

The controls are scored FIRST: the positive control (the trade's own forward return) must pass and the
placebo must fail (instrument checks c, d), otherwise no column table is written (exit 1).
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from research.indicator_voi import common as C
from research.indicator_voi import stats as S

OUT = C.RESULTS / "stage1.json"
INPUTS = [C.RESULTS / n for n in ("trades.feather", "deltas.feather", "columns.json")] + [C.INSTRUMENT]


def score(delta: np.ndarray, thr: float, tr: pd.DataFrame, u: dict) -> dict:
    bit = S.bits(delta, thr)
    era, net5, net15, fwd = tr["era"].to_numpy(), tr["net5"].to_numpy(), tr["net15"].to_numpy(), tr["fwd_ret"].to_numpy()
    m = bit >= 0
    sel = {e: m & (era == e) for e in C.ERAS}
    nets = {e: net5[sel[e]] for e in C.ERAS}
    bs = {e: bit[sel[e]] for e in C.ERAS}
    d = S.choose_direction(nets[C.SELECT_ERA], bs[C.SELECT_ERA])
    null = S.shift_null(nets, bs, u)
    row = {"direction": d, "gain": {}, "gain15": {}, "null_p95": {}, "null_p99": {}, "rank": {},
           "stratified_gain": {}, "n_kept": {}, "n": {}}
    for e in C.ERAS:
        keep = bs[e] == d
        row["gain"][e] = round(S.gain(nets[e], keep), 4)
        row["gain15"][e] = round(S.gain(net15[sel[e]], keep), 4)
        row["n_kept"][e], row["n"][e] = int(keep.sum()), int(len(keep))
        row["stratified_gain"][e] = round(S.stratified_gain(nets[e], keep, fwd[sel[e]]), 4)
    for e in C.CONFIRM:
        row["null_p95"][e] = round(float(np.nanpercentile(null[e], 95)), 4)
        row["null_p99"][e] = round(float(np.nanpercentile(null[e], 99)), 4)
        row["rank"][e] = round(S.percentile_rank(row["gain"][e], null[e]), 4)
    row["pass"] = bool(all(row["gain"][e] > row["null_p99"][e] for e in C.CONFIRM))
    ok = m & np.isfinite(fwd)
    row["spearman_fwd"] = round(float(spearmanr(delta[ok], fwd[ok])[0]), 4) if ok.sum() > 10 else None
    return row


def select_key(name: str, r: dict) -> tuple:
    return (min(r["rank"][e] for e in C.CONFIRM), float(np.mean([r["gain"][e] for e in C.CONFIRM])))


def groups(names: list[str], deltas: pd.DataFrame) -> list[list[str]]:
    """Connected components of |spearman| > 0.95 between deltas on common matched trades."""
    parent = {n: n for n in names}

    def find(x):
        while parent[x] != x:
            x = parent[x]
        return x
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            ok = deltas[a].notna() & deltas[b].notna()
            if ok.sum() > 10 and abs(spearmanr(deltas[a][ok], deltas[b][ok])[0]) > 0.95:
                parent[find(a)] = find(b)
    g: dict[str, list[str]] = {}
    for n in names:
        g.setdefault(find(n), []).append(n)
    return sorted(g.values(), key=len, reverse=True)


def main() -> int:
    rc = C.refuse_unless_registered(INPUTS)
    if rc:
        return rc
    ins = json.loads(C.INSTRUMENT.read_text())
    if not (ins.get("a_cache_equals_census", {}).get("ok") and ins.get("b_split_reproduced", {}).get("ok")):
        print("REFUSED: instrument checks (a, b) not OK -- run research.indicator_voi.instrument")
        return 1
    tr = pd.read_feather(C.RESULTS / "trades.feather")
    deltas = pd.read_feather(C.RESULTS / "deltas.feather")
    cols = json.loads((C.RESULTS / "columns.json").read_text())
    u = S.shift_u()
    ctl = {c: score(deltas[c].to_numpy(np.float64), cols[c]["threshold"], tr, u) for c in C.CONTROLS}
    c_ok, d_ok = ctl["ctl:fwd_ret"]["pass"], not ctl["ctl:placebo"]["pass"]
    ins["c_positive_control_passes"] = {"ok": bool(c_ok), **ctl["ctl:fwd_ret"]}
    ins["d_placebo_fails"] = {"ok": bool(d_ok), **ctl["ctl:placebo"]}
    ins["ok"] = bool(ins["a_cache_equals_census"]["ok"] and ins["b_split_reproduced"]["ok"] and c_ok and d_ok)
    C.write_json(C.INSTRUMENT, ins)
    print(f"controls: fwd_ret pass={c_ok} gain={ctl['ctl:fwd_ret']['gain']} p99={ctl['ctl:fwd_ret']['null_p99']}; "
          f"placebo pass={not d_ok} gain={ctl['ctl:placebo']['gain']}")
    if not ins["ok"]:
        print("INSTRUMENT_FAILED: no column table written")
        return 1
    rows = {}
    for c, v in cols.items():
        if c in C.CONTROLS:
            continue
        rows[c] = {"tag": v["tag"], **score(deltas[c].to_numpy(np.float64), v["threshold"], tr, u)} if v["eligible"] \
            else {"tag": v["tag"], "excluded": v["reason"]}
    scored = {c: r for c, r in rows.items() if "excluded" not in r}
    survivors = sorted(c for c, r in scored.items() if r["pass"])
    top = sorted(scored, key=lambda c: select_key(c, scored[c]), reverse=True)[:C.TOP_N]
    selection = sorted(set(survivors) | set(top))
    doc = {"n_value_columns": len(rows), "n_scored": len(scored), "n_excluded": len(rows) - len(scored),
           "survivors": survivors, "top20": top, "selection_stage2": selection,
           "expected_false_passes": round(len(scored) * 0.01 ** 2, 3),
           "survivor_groups": groups(survivors, deltas) if survivors else [],
           "controls": ctl, "columns": rows}
    C.write_json(OUT, doc)
    print(f"stage 1: {len(scored)} scored, {len(survivors)} pass: {survivors}")
    for c in top:
        r = scored[c]
        print(f"  {c:40s} {r['tag']:14s} d={r['direction']} gain late {r['gain']['late']:+.2f} (p99 {r['null_p99']['late']:+.2f}) "
              f"E0 {r['gain']['E0']:+.2f} (p99 {r['null_p99']['E0']:+.2f}) early {r['gain']['early']:+.2f} rho_fwd {r['spearman_fwd']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
