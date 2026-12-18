"""082 2022 check (research/kraken_hold/preregistration_y22.json; preregistration.json amendments 1 and 2).

Kraken g03 trained once on 2023-01-02..2026-09-07 (after the test era), seeds 1 and 2, tested on the four 2022 quarters
as research/bear2022's y22 procedure; books g03_y22, H_y22, HB_y22 (200-day switch), HD_y22 (30-day drawdown switch);
and HB, HD on the f00-f14 walk-forward (g03's models), to measure what each switch costs in 2023-26.

    PYTHONPATH=.:evaluation:NNNC ../../.venv/bin/python -m research.kraken_hold.y22 build|keys|pick S|check|verdict
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
STRAT = HERE.parents[1]
sys.path[:0] = [str(STRAT), str(STRAT / "evaluation"), str(STRAT / "NNNC")]

from research.kraken_hold import hold as HO  # noqa: E402  (registers H's walk-forward books in mk.BOOKS)
from research.kraken_maker import mk  # noqa: E402
from _crash_hold import bear_sets  # noqa: E402

GC, GT = mk.GC, mk.GT
NNNC, FOLDS = GC.NNNC, STRAT / "evaluation" / "folds"
OUT = HERE / "out_y22"
TR = "20230102-20260907"
Q = ["f00", "f01", "f02", "f03"]
CUT = 0.09443291685409393          # g03's own causal cut for a model trained through 2026-09-07 (f14's matched cut)
CFG = "user_data/strategies/config/config_wf_krk.json"
KRK = STRAT.parents[1] / GC.KRK_DIR
BASE = "NNNC_CS_ARO_KN_G03_Y22"
# label -> (class, mixin body); the y22 classes all resolve to the same model (switches are model-key ignored)
Y22 = {"g03": (BASE, None), "H": (f"{BASE}_CH", "CH_ON = True"),
       "HB": (f"{BASE}_CHB", 'CH_ON = True\n    CH_BEAR = "sma200"'),
       "HD": (f"{BASE}_CHD", 'CH_ON = True\n    CH_BEAR = "dd30"')}
WF = {"HB": ("NNNC_CS_ARO_KN_G03_CHB", 'CH_ON = True\n    CH_BEAR = "sma200"', "kn_chb"),
      "HD": ("NNNC_CS_ARO_KN_G03_CHD", 'CH_ON = True\n    CH_BEAR = "dd30"', "kn_chd")}
BOOKS_Y22 = {f"{l}y22_s{s}": (f"y22_{l.lower()}_{s}", s) for l in Y22 for s in (1, 2)}
BOOKS_WF = {f"{l}_s{s}": (f"{WF[l][2]}{'' if s == 1 else '_2'}", s) for l in WF for s in (1, 2)}
mk.BOOKS.update({**BOOKS_Y22, **BOOKS_WF})


def _plan(rid: str) -> dict:
    return json.loads((FOLDS / f"plan_{rid}.json").read_text())


def _write(rid: str, p: dict) -> None:
    from foldplan import validate_plan

    err = validate_plan(p)
    # the 2022 check tests BEFORE training (as research/bear2022's y22 plans): only that one rule may fail, and only
    # when the whole test window ends before training starts
    before = {f["fold_id"] for f in p["folds"] if f["test_end"] <= f["train_start"]}
    err = [e for e in err if not (e.split(":")[0] in before and "intersects its own training range" in e)]
    if err:
        raise SystemExit(f"REFUSED: {rid}: {err}")
    if before:
        p["stress_test_note"] = "2022 stress test: test window ends before training starts (not walk-forward)"
    p["validated"], p["validation_errors"] = True, []
    (FOLDS / f"plan_{rid}.json").write_text(json.dumps(p, indent=1) + "\n")


def _class(name: str, base: str, body: str, hold: bool = True) -> None:
    imp = ("from _crash_hold import CrashHoldMixin  # noqa: E402\n" if hold else "") + f"from {base} import {base}  # noqa: E402\n"
    parents = f"CrashHoldMixin, {base}" if hold else base
    (NNNC / f"{name}.py").write_text(
        "# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301\n# type: ignore\n"
        f'"""{name}: 082 2022 check (research/kraken_hold/y22.py; GENERATED)."""\n'
        "import sys\nfrom pathlib import Path\n\nsys.path.append(str(Path(__file__).parent))\n\n"
        f"{imp}\n\nclass {name}({parents}):\n    {body}\n")
    d = json.loads((NNNC / "NNNC_CS_ARO_KN_G03.json").read_text())
    d["strategy_name"] = name
    (NNNC / f"{name}.json").write_text(json.dumps(d, indent=4) + "\n")


def build() -> int:
    """classes and plans (no training, no P&L)"""
    _class(BASE, "NNNC_CS_ARO_KN_G03",
           f"WIDTH_CUTS = {{**NNNC_CS_ARO_KN_G03.WIDTH_CUTS, {TR!r}: {CUT!r}}}  # g03's cut for a model trained to 2026-09-07",
           hold=False)
    for lab, (cls, body) in Y22.items():
        if body:
            _class(cls, BASE, body)
    for lab, (cls, body, _) in WF.items():
        _class(cls, "NNNC_CS_ARO_KN_G03", body)
    src = _plan("kn_cs_aro_g03")
    quarters = [{k: f[k] for k in ("fold_id", "train_start", "train_end", "test_start", "test_end", "train_timerange",
                                   "test_timerange", "test_days")} for f in _plan("y22aro")["folds"]]
    assert [f["fold_id"] for f in quarters] == Q and all(f["train_timerange"] == TR for f in quarters)
    head = {k: v for k, v in src.items() if k not in ("folds", "note", "validated", "validation_errors", "thresholds",
                                                       "threshold_picks")}
    head.update(anchored=False, config=CFG, derived_from="kn_cs_aro_g03")
    thr14 = src["thresholds"]["f14"]

    def plan(rid, cls, folds, note, thr=None, s2=False):
        p = {**copy.deepcopy(head), "run_id": rid, "base_strategy": cls, "note": f"082 2022 check: {note}"}
        p["folds"] = [{**f, "strategy_class": f"{cls}_{f['fold_id']}" + ("_s2" if s2 else ""),
                       "model_dir": f"user_data/strategies/saved_data/{cls}_{f['fold_id']}" + ("_s2" if s2 else ""),
                       "arm_tag": f"{rid}_{f['fold_id']}", "status": "planned"} for f in folds]
        if thr is not None:
            p["thresholds"] = {f["fold_id"]: thr for f in folds}
        _write(rid, p)

    plan("y22_g03_tr", BASE, quarters[:1], "g03 TRAINING run on 2022 Q1 (placeholder threshold = g03's f14; "
         "evaluation never read); seed 2 via --seed 2", thr14)
    after = [{**quarters[0], "test_start": "2026-09-08", "test_end": "2026-09-30", "test_timerange": "20260908-20260930"}]
    plan("y22_g03_pick1", BASE, after, "PICK ONLY, seed 1 (test window moved after training; the validation tail "
         "depends on the training window only)", thr14)
    plan("y22_g03_pick2", BASE, after, "PICK ONLY, seed-2 classes", thr14, s2=True)
    for lab, (cls, _) in Y22.items():
        for s in (1, 2):
            plan(f"y22_{lab.lower()}_{s}", cls, quarters, f"{lab} seed {s}; threshold from pick (one value, all four "
                 "quarters)" + ("; run with --seed 2" if s == 2 else ""))
    for lab, (cls, _, rid) in WF.items():
        for s in (1, 2):
            r = f"{rid}{'' if s == 1 else '_2'}"
            p = copy.deepcopy(GC._plan(mk.SRC[s]))
            p.update(run_id=r, base_strategy=cls, derived_from=mk.SRC[s], note=f"kraken_hold 2022 check: {lab} f00-f14, seed {s}")
            for f in p["folds"]:
                f.update(strategy_class=f"{cls}_{f['fold_id']}", arm_tag=f"{r}_{f['fold_id']}", status="planned")
            GC._write(r, p)
    print("built")
    return 0


# ---- pick ---------------------------------------------------------------------------------------------------------
def pick(seed: int) -> int:
    """one agree threshold (share 0.5 of the validation-tail run starts, research/control_sizer/pick.py) on the seed's
    model, copied to the four quarters of every y22 book of that seed"""
    import pick_threshold as P
    from research.control_sizer import pick as CP

    orig = P._load_fold_context

    def ctx(cls, family, config):
        strat, cfg = orig(cls, family, config)
        cfg["datadir"] = KRK
        strat.config["datadir"] = KRK
        return strat, cfg

    P._load_fold_context = ctx
    t, extra = CP.pick("f00", FOLDS / f"plan_y22_g03_pick{seed}.json", seed)
    extra["threshold"] = t
    for lab in Y22:
        rid = f"y22_{lab.lower()}_{seed}"
        p = _plan(rid)
        p["thresholds"] = {f: t for f in Q}
        p["threshold_picks"] = {f: extra for f in Q}
        _write(rid, p)
    OUT.mkdir(exist_ok=True)
    (OUT / f"pick_s{seed}.json").write_text(json.dumps(extra, indent=1) + "\n")
    print("pick", seed, json.dumps(extra))
    return 0


# ---- keys ---------------------------------------------------------------------------------------------------------
def keys() -> int:
    tr = {s: GT._key("y22_g03_tr" if s == 1 else "y22_g03_pick2", "f00", s) for s in (1, 2)}
    bad = [(b, f) for b, (r, s) in BOOKS_Y22.items() for f in Q if GT._key(r, f, s) != tr[s]]
    bad += [(b, f) for b, (r, s) in BOOKS_WF.items() for f in GC.ALL if GT._key(r, f, s) != GC._expected_key("g03", s, f)]
    wf = {GC._expected_key("g03", s, f) for s in (1, 2) for f in GC.ALL}
    miss = [k for k in tr.values() if not (STRAT / "saved_data" / "models" / k).is_dir()]
    out = {"train_keys": tr, "bad": bad, "seed2_equals_seed1": tr[1] == tr[2],
           "equals_a_walk_forward_key": sorted(set(tr.values()) & wf), "missing": miss}
    OUT.mkdir(exist_ok=True)
    (OUT / "keys.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out))
    return 1 if bad or out["seed2_equals_seed1"] or out["equals_a_walk_forward_key"] or miss else 0


# ---- instrument ---------------------------------------------------------------------------------------------------
def _held(book: str, t: pd.DataFrame) -> pd.Series:
    r, s = mk.BOOKS[book]
    base = _plan(r)["base_strategy"] if r.startswith("y22") else GC._plan(r)["base_strategy"]
    k = set()
    for fid in GC.ALL:
        f = HO.SIDECAR / (f"{base}_{fid}" + ("" if s == 1 else "_s2") + ".jsonl")
        if f.is_file():
            k |= {(d["pair"], d["open"]) for d in map(json.loads, filter(str.strip, f.read_text().splitlines()))
                  if d.get("event") == "hold"}
    return pd.Series([(p, o.isoformat()) in k for p, o in zip(t.pair, t.open_date)], index=t.index)


def _switched_off(lab: str, t: pd.DataFrame) -> pd.Series:
    """crash entries the label's switch leaves with g03's exits"""
    b = bear_sets()
    sig = t.open_date.dt.floor("15min") - pd.Timedelta(minutes=15)
    if lab == "HB":
        return pd.Series([d.date() in b["sma200"] for d in t.open_date], index=t.index)
    if lab == "HD":
        return pd.Series([x in b["dd30"] for x in sig], index=t.index)
    return pd.Series(False, index=t.index)


def _log_y22(book: str, key: str) -> list:
    r, s = mk.BOOKS[book]
    bad = []
    for f in _plan(r)["folds"]:
        log = Path(f"/tmp/wf_arm_{f['arm_tag']}{'' if s == 1 else '_s2'}.log")
        txt = log.read_text(errors="ignore") if log.exists() else ""
        if f"Using data directory: {GC.KRK_DIR}" not in txt or f"saved_data/models/{key}/" not in txt:
            bad.append(f["fold_id"])
    return bad


def _sig(t: pd.DataFrame) -> set:
    return set(zip(t.pair, t.open_date.astype(str), t.close_date.astype(str), t.exit_reason, t.profit_abs.round(6)))


def check() -> int:
    ks = json.loads((OUT / "keys.json").read_text())["train_keys"]
    out = {"books": {}}
    cache = {b: mk.trades(b) for b in ("g03_s1", "g03_s2", *BOOKS_Y22, *BOOKS_WF)}
    for b in (*BOOKS_Y22, *BOOKS_WF):
        t, s = cache[b], int(b[-1])
        lab = b.split("y22")[0] if "y22" in b else b.split("_")[0]
        held, crash = _held(b, t), HO._crash(t)
        want = crash & ~_switched_off(lab, t) if lab != "g03" else pd.Series(False, index=t.index)
        r = {"trades": int(len(t)), "crash_entries": int(crash.sum()), "held": int(held.sum()),
             "held_not_wanted": int((held & ~want).sum()), "wanted_not_held": int((want & ~held).sum()),
             "held_cut_after_grace": int(((t.exit_reason == "trailing_stop_loss") & held).sum())}
        ok = len(t) > 0 and r["held_not_wanted"] == 0 and r["wanted_not_held"] == 0 and r["held_cut_after_grace"] == 0
        if "y22" in b:
            r["trades_per_quarter"] = {f: int((t.fold_id == f).sum()) for f in Q}
            r["folds_bad_log"] = _log_y22(b, ks[str(s)])
            ok &= not r["folds_bad_log"]
            if lab == "HB":
                r["identical_to_g03_y22"] = _sig(t) == _sig(cache[f"g03y22_s{s}"])
                ok &= r["identical_to_g03_y22"]
        else:
            ref = cache[f"g03_s{s}"]
            r["folds_bad_log"] = mk._log_ok(b)
            r["zero_trade_folds"] = sorted(set(GC.ALL) - set(t.fold_id.unique()))
            r["entry_overlap_vs_g03"] = {e: round(len(HO._key(t[t.era == e]) & HO._key(ref[ref.era == e]))
                                                  / max(1, len(HO._key(ref[ref.era == e]))), 4) for e in HO.H}
            r["switched_off_share_of_crash"] = {e: round(float((crash & ~want)[t.era == e].sum() / max(1, crash[t.era == e].sum())), 4)
                                                for e in HO.H}
            ok &= not r["folds_bad_log"] and not r["zero_trade_folds"] and min(r["entry_overlap_vs_g03"].values()) >= HO.OVERLAP_MIN
        r["pass"] = bool(ok)
        out["books"][b] = r
        print(b, json.dumps(r))
    out["pass"] = all(x["pass"] for x in out["books"].values())
    print("instrument", "PASS" if out["pass"] else "FAIL")
    OUT.mkdir(exist_ok=True)
    (OUT / "instrument.json").write_text(json.dumps(out, indent=1) + "\n")
    return 0 if out["pass"] else 1


# ---- verdict ------------------------------------------------------------------------------------------------------
def _y22(t: pd.DataFrame) -> dict:
    """2022 at Kraken taker net (tier by the book's own volume): quarterly wallet % on a fresh 10k each, their sum, and
    the chained drawdown of closed trades by close date on one 10k wallet"""
    from research.venue_kraken.tiers import with_tiers

    w = with_tiers(t)
    q = {f: round(100 * float(w.net_taker[w.fold_id == f].sum()) / GC.WALLET, 2) for f in Q}
    eq = w.sort_values("close_date").net_taker.cumsum() + GC.WALLET
    eq = pd.concat([pd.Series([GC.WALLET]), eq.reset_index(drop=True)])
    dd = round(float(-100 * (eq / eq.cummax() - 1).min()), 2)
    ret = t.close_rate / t.open_rate - 1
    return {"quarters": q, "y2022": round(sum(q.values()), 2), "chained_dd": dd,
            "risk_met": sum(q.values()) >= -15 and dd <= 25, "trades": int(len(t)),
            "deep_stops": int(((t.exit_reason == "stop_loss") & (ret < -0.12)).sum()),
            "max_hold_exits": int((t.exit_reason == "max_hold").sum())}


def verdict() -> int:
    ins = json.loads((OUT / "instrument.json").read_text())
    if not ins["pass"]:
        print("REFUSED: instrument failed -- INCONCLUSIVE, no P&L read")
        return 1
    from research.cash_hurdle.cash import add_floor

    y = {b: _y22(mk.trades(b)) for b in BOOKS_Y22}
    risk = {l: all(y[f"{l}y22_s{s}"]["risk_met"] for s in (1, 2)) for l in Y22}
    wf = {b: mk.pct(b, mk.trades(b)) for b in ("g03_s1", "g03_s2", "H_s1", "H_s2", *BOOKS_WF)}
    m = lambda l, e: round((wf[f"{l}_s1"][e] + wf[f"{l}_s2"][e]) / 2, 2)
    basis = "Kraken fee tiers (taker), 15-minute candles, 10,000 USD wallet"
    sw = {}
    for l in WF:
        sw[l] = {"seed_mean": {e: m(l, e) for e in HO.H},
                 "within_1pt_of_H": all(m("H", e) - m(l, e) <= 1.0 for e in HO.H),
                 "beats_g03_both_halves_both_seeds": all(wf[f"{l}_s{s}"][e] > wf[f"g03_s{s}"][e] for s in (1, 2) for e in HO.H),
                 "risk_met_both_seeds": risk[l], "cash_floor": add_floor({e: m(l, e) for e in HO.H}, basis=basis)}
        sw[l]["qualifies"] = sw[l]["within_1pt_of_H"] and sw[l]["beats_g03_both_halves_both_seeds"] and risk[l]
    if risk["H"]:
        dec = "H meets both RISK goals on both seeds: H goes forward unchanged; HB and HD reported only"
    elif not risk["g03"]:
        dec = "g03 itself misses a RISK goal: reported; no switch replaces H on this check"
    else:
        q = [l for l in WF if sw[l]["qualifies"]]
        if not q:
            dec = "H misses a RISK goal and neither HB nor HD qualifies: neither goes forward as is"
        else:
            best = max(q, key=lambda l: (sum(sw[l]["seed_mean"].values()) / 2, l == "HB"))
            dec = f"H misses a RISK goal; {best} qualifies{' (both did; higher mean of its halves)' if len(q) > 1 else ''}: {best} replaces H"
    doc = {"basis": "2022: Kraken taker net, four quarters on a fresh 10k wallet each, summed; chained drawdown of closed "
                    "trades on one 10k wallet. f00-f14: %/yr at a fixed 10,000 USD wallet, Kraken fee tiers, all taker.",
           "y2022": y, "risk_met_both_seeds": risk, "walk_forward_pct_per_year": wf,
           "H_seed_mean": {e: m("H", e) for e in HO.H}, "g03_seed_mean": {e: m("g03", e) for e in HO.H},
           "switches": sw, "decision": dec}
    (OUT / "verdict.json").write_text(json.dumps(doc, indent=1, default=bool) + "\n")
    print(json.dumps({k: v for k, v in doc.items() if k != "walk_forward_pct_per_year"}, indent=1, default=bool))
    return 0


if __name__ == "__main__":
    c = sys.argv[1]
    raise SystemExit(pick(int(sys.argv[2])) if c == "pick" else {"build": build, "keys": keys, "check": check,
                                                                  "verdict": verdict}[c]())
