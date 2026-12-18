"""082 option 1 (research/kraken_hold/preregistration.json amendment 3): every book at 1-minute detail.

  2022 (the 2022-check models and thresholds, seeds 1+2):  g03_y22m, H_y22m, E2_y22m, HE2_y22m
  f00-f14 (g03's models, seeds 1+2):                      H_1m, HE2_1m  (+ g03_1m, E2_1m from research/kraken_maker m1)

    PYTHONPATH=.:evaluation:NNNC ../../.venv/bin/python -m research.kraken_hold.opt1 build|keys|check|verdict
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
STRAT = HERE.parents[1]
sys.path[:0] = [str(STRAT), str(STRAT / "evaluation"), str(STRAT / "NNNC")]

from research.kraken_hold import y22 as Y  # noqa: E402  (registers 082 and 2022-check books)
from research.kraken_hold import hold as HO  # noqa: E402
from research.kraken_maker import m1 as M1  # noqa: E402  (registers g03_1m / E2_1m books; 1m trade reader)
from research.kraken_maker import mk  # noqa: E402

GC, GT = mk.GC, mk.GT
NNNC = GC.NNNC
OUT = HERE / "out_opt1"
CFG1, CFG1MK = M1.CFG["g03"], M1.CFG["E2"]
G03 = "NNNC_CS_ARO_KN_G03"
# label -> (walk-forward class, 2022 class, hold, maker)
LAB = {"g03": (None, Y.BASE, False, False), "H": (f"{G03}_CHM", f"{Y.BASE}_CHM", True, False),
       "E2": (None, f"{Y.BASE}_MKE2", False, True), "HE2": (f"{G03}_CHE2", f"{Y.BASE}_CHE2", True, True)}
BOOKS_Y = {f"{l}y22m_s{s}": (f"y22m_{l.lower()}_{s}", s) for l in LAB for s in (1, 2)}
BOOKS_W = {f"{l}1m_s{s}": (f"kn_{l.lower()}_1m{'' if s == 1 else '_2'}", s) for l in ("H", "HE2") for s in (1, 2)}
mk.BOOKS.update({**BOOKS_Y, **BOOKS_W})
REF_W = {"g03": "g03_1m_s{s}", "E2": "E2_1m_s{s}", "H": "H1m_s{s}", "HE2": "HE21m_s{s}"}


def _lab(book: str) -> str:
    return book.split("y22m")[0] if "y22m" in book else book.split("1m")[0].rstrip("_")


def _class(name: str, base: str, hold: bool, maker: bool) -> None:
    mix, parents, body = [], [], []
    if hold:
        mix.append("from _crash_hold import CrashHoldMixin  # noqa: E402")
        parents.append("CrashHoldMixin")
        body.append("CH_ON = True")
    if maker:
        mix.append("from _mk_exec import MakerMixin  # noqa: E402")
        parents.append("MakerMixin")
        body += ["MK_ENTRY = True", "MK_FALLBACK = True"]
    if hold and maker:   # each mixin's model-key exclusions, combined (the first mixin's tuple would hide the other's)
        body += ["MODEL_KEY_IGNORED = CrashHoldMixin.MODEL_KEY_IGNORED + MakerMixin.MODEL_KEY_IGNORED",
                 "MODEL_KEY_METHODS_IGNORED = CrashHoldMixin.MODEL_KEY_METHODS_IGNORED + MakerMixin.MODEL_KEY_METHODS_IGNORED"]
    (NNNC / f"{name}.py").write_text(
        "# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301\n# type: ignore\n"
        f'"""{name}: 082 option 1, 1-minute books (research/kraken_hold/opt1.py; GENERATED)."""\n'
        "import sys\nfrom pathlib import Path\n\nsys.path.append(str(Path(__file__).parent))\n\n"
        + "\n".join(mix) + f"\nfrom {base} import {base}  # noqa: E402\n\n\n"
        f"class {name}({', '.join(parents + [base])}):\n    " + "\n    ".join(body) + "\n")
    d = json.loads((NNNC / f"{G03}.json").read_text())
    d["strategy_name"] = name
    (NNNC / f"{name}.json").write_text(json.dumps(d, indent=4) + "\n")


def build() -> int:
    for lab, (wcls, ycls, hold, maker) in LAB.items():
        if ycls != Y.BASE:
            _class(ycls, Y.BASE, hold, maker)
        if wcls:
            _class(wcls, G03, hold, maker)
    for lab, (wcls, ycls, hold, maker) in LAB.items():
        cfg = CFG1MK if maker else CFG1
        for s in (1, 2):
            src = Y._plan(f"y22_g03_{s}")              # 2022-check quarters, its picked threshold
            p = copy.deepcopy(src)
            r = f"y22m_{lab.lower()}_{s}"
            p.update(run_id=r, base_strategy=ycls, config=cfg, derived_from=f"y22_g03_{s}",
                     note=f"082 option 1 (amendment 3): {lab} in 2022 at 1-minute detail, seed {s}")
            for f in p["folds"]:
                f.update(strategy_class=f"{ycls}_{f['fold_id']}", model_dir=f"user_data/strategies/saved_data/{ycls}_{f['fold_id']}",
                         arm_tag=f"{r}_{f['fold_id']}", status="planned")
            p.pop("validated", None)
            Y._write(r, p)
            if wcls:
                r = f"kn_{lab.lower()}_1m{'' if s == 1 else '_2'}"
                p = copy.deepcopy(GC._plan(mk.SRC[s]))
                p.update(run_id=r, base_strategy=wcls, config=cfg, derived_from=mk.SRC[s],
                         note=f"082 option 1 (amendment 3): {lab} f00-f14 at 1-minute detail, seed {s}")
                for f in p["folds"]:
                    f.update(strategy_class=f"{wcls}_{f['fold_id']}", arm_tag=f"{r}_{f['fold_id']}", status="planned")
                GC._write(r, p)
    print("built")
    return 0


def keys() -> int:
    tr = json.loads((Y.OUT / "keys.json").read_text())["train_keys"]
    bad = [(b, f) for b, (r, s) in BOOKS_Y.items() for f in Y.Q if GT._key(r, f, s) != tr[str(s)]]
    bad += [(b, f) for b, (r, s) in BOOKS_W.items() for f in GC.ALL if GT._key(r, f, s) != GC._expected_key("g03", s, f)]
    print("model keys differing from expected:", bad or "none")
    return 1 if bad else 0


# ---- readout ------------------------------------------------------------------------------------------------------
def net(book: str, t: pd.DataFrame) -> pd.DataFrame:
    """Kraken net (as research/kraken_maker/mk.net): maker books' entries filled before their bar closed pay the
    maker fee and no half-spread; every other leg taker + 2 bp; tiers by the book's own volume"""
    from research.venue_kraken.tiers import BT_FEE, SPREAD, with_tiers

    w = with_tiers(t)
    em = w.entry_first_bar.astype(bool) & bool(LAB[_lab(book)][3])
    fin = np.where(em, w.f_maker, w.f_taker)
    w["net"] = w.profit_abs - w.stake * (fin + w.f_taker - 2 * BT_FEE) - w.stake * SPREAD * ((~em).astype(int) + 1)
    return w


def _held(book: str, t: pd.DataFrame) -> pd.Series:
    r, s = mk.BOOKS[book]
    base = GC._plan(r)["base_strategy"]
    k = set()
    for fid in GC.ALL:
        f = HO.SIDECAR / (f"{base}_{fid}" + ("" if s == 1 else "_s2") + ".jsonl")
        if f.is_file():
            k |= {(d["pair"], d["open"]) for d in map(json.loads, filter(str.strip, f.read_text().splitlines()))
                  if d.get("event") == "hold"}
    return pd.Series([(p, o.isoformat()) in k for p, o in zip(t.pair, t.open_date)], index=t.index)


def _log_bad(book: str, key: str) -> list:
    r, s = mk.BOOKS[book]
    cfg = CFG1MK if LAB[_lab(book)][3] else CFG1
    bad = []
    for f in GC._tags(r, s)["folds"]:
        log = Path(f"/tmp/wf_arm_{f['arm_tag']}.log")
        txt = log.read_text(errors="ignore") if log.exists() else ""
        k = key or GC._expected_key("g03", s, f["fold_id"])
        if f"Using config: {cfg} ..." not in txt or f"saved_data/models/{k}/" not in txt:
            bad.append(f["fold_id"])
    return bad


def check() -> int:
    tr = json.loads((Y.OUT / "keys.json").read_text())["train_keys"]
    cache = {b: M1.trades(b) for b in (*BOOKS_Y, *BOOKS_W, "g03_1m_s1", "g03_1m_s2", "E2_1m_s1", "E2_1m_s2")}
    out = {"books": {}}
    for b in (*BOOKS_Y, *BOOKS_W):
        t, s, lab = cache[b], int(b[-1]), _lab(b)
        hold, maker = LAB[lab][2], LAB[lab][3]
        held, crash = _held(b, t), HO._crash(t)
        want = crash if hold else pd.Series(False, index=t.index)
        r = {"trades": int(len(t)), "crash_entries": int(crash.sum()), "held": int(held.sum()),
             "held_not_wanted": int((held & ~want).sum()), "wanted_not_held": int((want & ~held).sum()),
             "held_cut_after_grace": int(((t.exit_reason == "trailing_stop_loss") & held).sum()),
             "folds_bad_log": _log_bad(b, tr[str(s)] if "y22m" in b else None)}
        ok = len(t) > 0 and not (r["held_not_wanted"] or r["wanted_not_held"] or r["held_cut_after_grace"] or r["folds_bad_log"])
        if maker:
            ref = cache[f"E2_1m_s{s}"].entry_first_bar.mean()
            r["maker_fill_share"] = round(float(t.entry_first_bar.mean()), 4)
            r["maker_fill_ratio_vs_E2_1m"] = round(float(t.entry_first_bar.mean() / ref), 3)
            ok &= 0.5 <= r["maker_fill_ratio_vs_E2_1m"] <= 1.5
        if "y22m" in b:
            r["trades_per_quarter"] = {f: int((t.fold_id == f).sum()) for f in Y.Q}
        else:
            ref = cache[f"{'E2' if maker else 'g03'}_1m_s{s}"]
            r["zero_trade_folds"] = sorted(set(GC.ALL) - set(t.fold_id.unique()))
            r["entry_overlap"] = {e: round(len(HO._key(t[t.era == e]) & HO._key(ref[ref.era == e]))
                                           / max(1, len(HO._key(ref[ref.era == e]))), 4) for e in HO.H}
            ok &= not r["zero_trade_folds"] and min(r["entry_overlap"].values()) >= HO.OVERLAP_MIN
        r["pass"] = bool(ok)
        out["books"][b] = r
        print(b, json.dumps(r))
    out["pass"] = all(x["pass"] for x in out["books"].values())
    print("instrument", "PASS" if out["pass"] else "FAIL")
    OUT.mkdir(exist_ok=True)
    (OUT / "instrument.json").write_text(json.dumps(out, indent=1) + "\n")
    return 0 if out["pass"] else 1


def _y22(b: str, t: pd.DataFrame) -> dict:
    w = net(b, t)
    q = {f: round(100 * float(w.net[w.fold_id == f].sum()) / GC.WALLET, 2) for f in Y.Q}
    eq = pd.concat([pd.Series([GC.WALLET]), (w.sort_values("close_date").net.cumsum() + GC.WALLET).reset_index(drop=True)])
    dd = round(float(-100 * (eq / eq.cummax() - 1).min()), 2)
    ret = t.close_rate / t.open_rate - 1
    return {"quarters": q, "y2022": round(sum(q.values()), 2), "chained_dd": dd, "risk_met": sum(q.values()) >= -15 and dd <= 25,
            "gross_at_0.10pct_side": round(100 * float(t.profit_abs.sum()) / GC.WALLET, 2), "trades": int(len(t)),
            "deep_stops": int(((t.exit_reason == "stop_loss") & (ret < -0.12)).sum()),
            "maker_fill_share": round(float(t.entry_first_bar.mean()), 4) if LAB[_lab(b)][3] else 0.0}


def _pct(b: str, t: pd.DataFrame) -> dict:
    from research.venue_kraken.tiers import YEARS

    w = net(b, t)
    return {e: round(100 * float(w.net[w.era == e].sum()) / GC.WALLET / YEARS[e], 2) for e in HO.H} | {"trades": int(len(w))}


def verdict() -> int:
    if not json.loads((OUT / "instrument.json").read_text())["pass"]:
        print("REFUSED: instrument failed -- INCONCLUSIVE, no P&L read")
        return 1
    from research.cash_hurdle.cash import add_floor

    y = {b: _y22(b, M1.trades(b)) for b in BOOKS_Y}
    wf = {REF_W[l].format(s=s): _pct(REF_W[l].format(s=s), M1.trades(REF_W[l].format(s=s))) for l in LAB for s in (1, 2)}
    v = lambda l, s, e: wf[REF_W[l].format(s=s)][e]
    m = {l: {e: round((v(l, 1, e) + v(l, 2, e)) / 2, 2) for e in HO.H} for l in LAB}
    beats = lambda a, c: all(v(a, s, e) > v(c, s, e) for s in (1, 2) for e in HO.H)
    a = beats("H", "g03")
    b = beats("HE2", "H") and beats("HE2", "E2")
    if b:
        cand = "HE2"
    else:
        pool = [l for l in (["H"] if a else []) + ["E2"]]
        cand = max(pool, key=lambda l: sum(m[l].values()) / 2)
    basis = "Kraken fee tiers, E2 maker entries, 1-minute detail, 10,000 USD wallet"
    risk = {l: all(y[f"{l}y22m_s{s}"]["risk_met"] for s in (1, 2)) for l in LAB}
    doc = {"basis": "1-minute detail everywhere. 2022: quarters on a fresh 10k wallet, summed; chained drawdown on one 10k "
                    "wallet. f00-f14: %/yr at a fixed 10k wallet. Kraken tiers by the book's volume; maker books' in-bar "
                    "entry fills pay maker, other legs taker + 2 bp.",
           "y2022": y, "risk_met_both_seeds": risk, "walk_forward_pct_per_year": wf, "seed_mean": m,
           "a_H_confirmed_at_1m": a, "b_HE2_stack_kept": b,
           "gains": {"H_vs_g03": {f"s{s}": {e: round(v("H", s, e) - v("g03", s, e), 2) for e in HO.H} for s in (1, 2)},
                     "HE2_vs_H": {f"s{s}": {e: round(v("HE2", s, e) - v("H", s, e), 2) for e in HO.H} for s in (1, 2)},
                     "HE2_vs_E2": {f"s{s}": {e: round(v("HE2", s, e) - v("E2", s, e), 2) for e in HO.H} for s in (1, 2)}},
           "candidate": cand, "candidate_cash_floor": add_floor(m[cand], basis=basis),
           "candidate_2022": {s: y[f"{cand}y22m_s{s}"] for s in (1, 2)}}
    OUT.mkdir(exist_ok=True)
    (OUT / "verdict.json").write_text(json.dumps(doc, indent=1, default=bool) + "\n")
    print(json.dumps({k: x for k, x in doc.items() if k not in ("walk_forward_pct_per_year", "y2022")}, indent=1, default=bool))
    for b_, r in y.items():
        print(b_, r["quarters"], r["y2022"], r["chained_dd"], r["gross_at_0.10pct_side"])
    return 0


if __name__ == "__main__":
    raise SystemExit({"build": build, "keys": keys, "check": check, "verdict": verdict}[sys.argv[1]]())
