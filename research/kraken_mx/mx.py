"""086 Kraken maker exits with a taker fallback (MX) on HE2 + S25 (research/kraken_mx/preregistration.json).

  books  MX1m_s{s} (f00-f14), MXy22m_s{s} (2022), MX_f15m_s{s} (f15); comparators S251m_s{s}, S25y22m_s{s}, HE2S25_f15m_s{s}

    PYTHONPATH=.:evaluation:NNNC ../../.venv/bin/python -m research.kraken_mx.mx build|keys|smoke|check|verdict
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
ROOT = STRAT.parents[1]
sys.path[:0] = [str(STRAT), str(STRAT / "evaluation"), str(STRAT / "NNNC")]

from research.forward_f15 import f15 as F  # noqa: E402
from research.kraken_hold import f15h  # noqa: E402  (registers HE2S25_f15m_s{s})
from research.kraken_hold import hold as HO  # noqa: E402
from research.kraken_hold import opt1 as O  # noqa: E402
from research.kraken_hold import opt3  # noqa: E402  (registers S251m_s{s}, S25y22m_s{s})
from research.kraken_hold import y22 as Y  # noqa: E402
from research.kraken_maker import m1 as M1  # noqa: E402
from research.kraken_maker import mk  # noqa: E402

GC, GT, NNNC = O.GC, O.GT, O.NNNC
OUT = HERE / "out"
SIDECAR = HERE / "sidecar"
SEEDS = (1, 2)
PARENT = {"wf": opt3.WCLS["S25"], "y22": opt3.YCLS["S25"], "f15": f15h.LAB["HE2S25"][0]}
CLS = {k: f"{v}MX" for k, v in PARENT.items()}
CFG_SRC = {"wf": "config_wf_krk_mk_1m.json", "f15": "config_wf_krk_mk_f15_1m.json"}
CFG = {"wf": "user_data/strategies/config/config_wf_krk_mkx_1m.json", "f15": "user_data/strategies/config/config_wf_krk_mkx_f15_1m.json"}
CFG["y22"] = CFG["wf"]
RID = {"wf": lambda s: f"kn_he2s25mx_1m{'' if s == 1 else '_2'}", "y22": lambda s: f"y22m_he2s25mx_{s}", "f15": lambda s: f"f15m_he2s25mx_{s}"}
BOOK = {"wf": "MX1m_s{s}", "y22": "MXy22m_s{s}", "f15": "MX_f15m_s{s}"}
REF = {"wf": "S251m_s{s}", "y22": "S25y22m_s{s}", "f15": "HE2S25_f15m_s{s}"}
SMOKE = "kn_mxsmoke"
mk.BOOKS.update({BOOK[p].format(s=s): (RID[p](s), s) for p in BOOK for s in SEEDS})
NOT_CUSTOM = {"stop_loss", "trailing_stop_loss", "roi", "force_exit", "stoploss_on_exchange", "liquidation", "emergency_exit"}


# ---- build --------------------------------------------------------------------------------------------------------
def _configs() -> None:
    for p, src in CFG_SRC.items():
        txt = (STRAT / "config" / src).read_text()
        for a, b in (('"exit": "market",', '"exit": "limit",'), ('"exit": 10,', '"exit": 20,')):
            assert txt.count(a) == 1, (src, a)
            txt = txt.replace(a, b)
        (ROOT / CFG[p]).write_text(f"// 086 maker exits (research/kraken_mx/mx.py; GENERATED): {src} with order_types.exit limit, "
                                   "unfilledtimeout.exit 20 min\n" + txt)


def _class(name: str, parent: str) -> None:
    (NNNC / f"{name}.py").write_text(
        "# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301\n# type: ignore\n"
        f'"""{name}: 086 maker exits with a taker fallback on {parent} (research/kraken_mx/mx.py; GENERATED)."""\n'
        "import sys\nfrom pathlib import Path\n\nsys.path.append(str(Path(__file__).parent))\n\n"
        f"from _mk_exit import MakerExitMixin  # noqa: E402\nfrom {parent} import {parent}  # noqa: E402\n\n\n"
        f"class {name}(MakerExitMixin, {parent}):\n    MX_ON = True\n"
        f"    MODEL_KEY_IGNORED = MakerExitMixin.MODEL_KEY_IGNORED + {parent}.MODEL_KEY_IGNORED\n"
        f"    MODEL_KEY_METHODS_IGNORED = MakerExitMixin.MODEL_KEY_METHODS_IGNORED + {parent}.MODEL_KEY_METHODS_IGNORED\n")
    d = json.loads((NNNC / f"{parent}.json").read_text())
    d["strategy_name"] = name
    (NNNC / f"{name}.json").write_text(json.dumps(d, indent=4) + "\n")


def build() -> int:
    _configs()
    for p in PARENT:
        _class(CLS[p], PARENT[p])
    for s in SEEDS:
        src = opt3.BOOKS_W[f"S251m_s{s}"][0]
        q = copy.deepcopy(GC._plan(src))
        r = RID["wf"](s)
        q.update(run_id=r, base_strategy=CLS["wf"], derived_from=src, config=CFG["wf"],
                 note=f"086 maker exits on HE2 + S25 f00-f14 at 1-minute detail, seed {s}")
        for f in q["folds"]:
            f.update(strategy_class=f"{CLS['wf']}_{f['fold_id']}", arm_tag=f"{r}_{f['fold_id']}", status="planned")
        GC._write(r, q)
        src = opt3.BOOKS_Y[f"S25y22m_s{s}"][0]
        q = copy.deepcopy(Y._plan(src))
        r = RID["y22"](s)
        q.update(run_id=r, base_strategy=CLS["y22"], derived_from=src, config=CFG["y22"],
                 note=f"086 maker exits on HE2 + S25 in 2022 at 1-minute detail, seed {s}")
        for f in q["folds"]:
            f.update(strategy_class=f"{CLS['y22']}_{f['fold_id']}", model_dir=f"user_data/strategies/saved_data/{CLS['y22']}_{f['fold_id']}",
                     arm_tag=f"{r}_{f['fold_id']}", status="planned")
        for k in ("validated", "validation_errors", "stress_test_note"):
            q.pop(k, None)
        Y._write(r, q)
        src = f"f15_g03_{s}"
        F._derive(RID["f15"](s), src, CLS["f15"], CFG["f15"], f"086 maker exits on HE2 + S25 on f15 at 1-minute detail, seed {s}",
                  F._plan(src)["thresholds"]["f15"])
    # smoke: seed 1, fold f14 only, its own run id (mechanics check; P&L not read)
    q = copy.deepcopy(GC._plan(RID["wf"](1)))
    q.update(run_id=SMOKE, note="086 smoke run (mechanics only; P&L not read)")
    q["folds"] = [dict(f, arm_tag=f"{SMOKE}_{f['fold_id']}") for f in q["folds"] if f["fold_id"] == "f14"]
    GC._write(SMOKE, q)
    print("built")
    return 0


def keys() -> int:
    tr = json.loads((Y.OUT / "keys.json").read_text())["train_keys"]
    bad = []
    for s in SEEDS:
        bad += [("wf", s, f) for f in GC.ALL if GT._key(RID["wf"](s), f, s) != GC._expected_key("g03", s, f)]
        bad += [("y22", s, f) for f in Y.Q if GT._key(RID["y22"](s), f, s) != tr[str(s)]]
        if F._key(RID["f15"](s), s) != F.expected_key(f"g03_s{s}"):
            bad.append(("f15", s))
    print("model keys differing from expected:", bad or "none")
    return 1 if bad else 0


# ---- readout ------------------------------------------------------------------------------------------------------
def _period(b: str) -> str:
    return "f15" if "_f15m" in b else ("y22" if "y22m" in b else "wf")


def _folds(p: str) -> tuple:
    return GC.ALL if p == "wf" else (Y.Q if p == "y22" else ("f15",))


def _events(b: str) -> dict:
    """(pair, open ISO) -> list of sidecar events for that trade"""
    p, s = _period(b), mk.BOOKS[b][1]
    out: dict = {}
    for fid in _folds(p):
        f = SIDECAR / (f"{CLS[p]}_{fid}" + ("" if s == 1 else "_s2") + ".jsonl")
        if f.is_file():
            for d in map(json.loads, filter(str.strip, f.read_text().splitlines())):
                out.setdefault((d["pair"], d["open"]), []).append(d)
    return out


def _xm(t: pd.DataFrame, ev: dict) -> pd.Series:
    return pd.Series([any(e["event"] == "fill" for e in ev.get((p, o.isoformat()), [])) for p, o in zip(t.pair, t.open_date)],
                     index=t.index)


def net(t: pd.DataFrame, xm: pd.Series | None = None) -> pd.DataFrame:
    """Kraken net with maker entries (in-bar fills, as E2) and maker exits where a post filled (maker fee, no spread)"""
    from research.venue_kraken.tiers import BT_FEE, SPREAD, with_tiers

    w = with_tiers(t)
    em = w.entry_first_bar.astype(bool)
    xm = pd.Series(False, index=w.index) if xm is None else xm.reindex(w.index).astype(bool)
    fin, fout = np.where(em, w.f_maker, w.f_taker), np.where(xm, w.f_maker, w.f_taker)
    w["net"] = w.profit_abs - w.stake * (fin + fout - 2 * BT_FEE) - w.stake * SPREAD * ((~em).astype(int) + (~xm).astype(int))
    w["exit_maker"] = xm.to_numpy()
    return w


def _log_bad(b: str, p: str, key_for) -> list:
    r, s = mk.BOOKS[b]
    dd = json.loads("\n".join(l for l in (ROOT / CFG[p]).read_text().splitlines() if not l.lstrip().startswith("//")))["datadir"]
    bad = []
    for f in GC._tags(r, s)["folds"]:
        log = Path(f"/tmp/wf_arm_{f['arm_tag']}.log")
        txt = log.read_text(errors="ignore") if log.exists() else ""
        k = key_for(f["fold_id"])
        real = (STRAT / "saved_data" / "models" / k).resolve()       # the store dir may link to an older model dir
        if (f"Using config: {CFG[p]} ..." not in txt or f"Using data directory: {dd} ..." not in txt
                or not (f"saved_data/models/{k}/" in txt or f"MLX model loaded: {real}/" in txt)):
            bad.append(f["fold_id"])
    return bad


def _mech(t: pd.DataFrame, ev: dict) -> dict:
    custom = ~t.exit_reason.isin(NOT_CUSTOM)
    ks = [(p, o.isoformat()) for p, o in zip(t.pair, t.open_date)]
    posts = [[e for e in ev.get(k, []) if e["event"] == "post"] for k in ks]
    fills = [[e for e in ev.get(k, []) if e["event"] == "fill"] for k in ks]
    fbf = [[e for e in ev.get(k, []) if e["event"] == "fallback_fill"] for k in ks]
    no_post = sum(1 for c, ps in zip(custom, posts) if c and not ps)
    unacc = sum(1 for c, ps, fi, fb in zip(custom, posts, fills, fbf) if c and ps and not fi and not fb)
    early = bad_px = 0
    for ps, fi in zip(posts, fills):
        for e in fi:
            pm = [x for x in ps if x["time"] == e["order_time"]]
            early += int(not pm or e["at"] <= e["order_time"])
            bad_px += int(bool(pm) and abs(e["price"] - pm[0]["price"]) > 1e-9 * max(1.0, pm[0]["price"]))
    n_c = int(custom.sum())
    n_mk = int(sum(1 for c, fi in zip(custom, fills) if c and fi))
    return {"custom_exits": n_c, "custom_no_post": no_post, "custom_unaccounted": unacc, "fills_at_or_before_post": early,
            "fills_off_post_price": bad_px, "maker_share_of_custom": round(n_mk / max(1, n_c), 4),
            "posts_superseded_by_stop_or_roi": int(sum(1 for c, ps in zip(custom, posts) if (not c) and ps))}


def _key_for(p: str, s: int):
    tr = json.loads((Y.OUT / "keys.json").read_text())["train_keys"]
    return {"wf": lambda f: GC._expected_key("g03", s, f), "y22": lambda f: tr[str(s)],
            "f15": lambda f: F.expected_key(f"g03_s{s}")}[p]


def _holds(cls: str, p: str, s: int) -> int:
    n = 0
    for fid in _folds(p):
        f = HO.SIDECAR / (f"{cls}_{fid}" + ("" if s == 1 else "_s2") + ".jsonl")
        if f.is_file():
            n += sum(1 for l in f.read_text().splitlines() if '"hold"' in l)
    return n


def _same_stake(t: pd.DataFrame, ref: pd.DataFrame) -> float:
    j = t.merge(ref, on=["pair", "open_date"], suffixes=("", "_ref"))
    return round(float(np.mean(np.isclose(j.stake_amount, j.stake_amount_ref, rtol=0.02))), 4)


def _entries(t: pd.DataFrame) -> set:
    return set(zip(t.pair, t.open_date))


def check(books: list | None = None) -> int:
    out, ok_all = {"books": {}}, True
    for p in BOOK:
        for s in SEEDS:
            b = BOOK[p].format(s=s)
            if books and b not in books:
                continue
            t, ref, ev = M1.trades(b), M1.trades(REF[p].format(s=s)), _events(b)
            r = {"trades": int(len(t)), "trade_ratio_vs_ref": round(len(t) / max(1, len(ref)), 3),
                 "folds_bad_log": _log_bad(b, p, _key_for(p, s)), **_mech(t, ev),
                 "stake_same_share": _same_stake(t, ref),                                    # amendment 1
                 "holds_vs_ref": [_holds(CLS[p], p, s), _holds(PARENT[p], p, s)]}
            if p == "wf":
                r["zero_trade_folds"] = sorted(set(GC.ALL) - set(t.fold_id.unique()))
                r["entry_overlap_vs_ref"] = {e: round(len(_entries(t[t.era == e]) & _entries(ref[ref.era == e]))
                                                      / max(1, len(_entries(ref[ref.era == e]))), 4) for e in HO.H}
                ov = min(r["entry_overlap_vs_ref"].values())
            else:
                ov = r["entry_overlap_vs_ref"] = round(len(_entries(t) & _entries(ref)) / max(1, len(_entries(ref))), 4)
            ok = (len(t) > 0 and not r["folds_bad_log"] and not r.get("zero_trade_folds") and 0.95 <= r["trade_ratio_vs_ref"] <= 1.05
                  and ov >= 0.9 and not (r["custom_no_post"] or r["custom_unaccounted"] or r["fills_at_or_before_post"]
                                         or r["fills_off_post_price"]) and r["maker_share_of_custom"] > 0.3
                  and r["stake_same_share"] >= 0.98 and 0.95 <= r["holds_vs_ref"][0] / max(1, r["holds_vs_ref"][1]) <= 1.05)
            r["pass"] = bool(ok)
            ok_all &= ok
            out["books"][b] = r
            print(b, json.dumps(r))
    out["pass"] = bool(ok_all)
    print("instrument", "PASS" if out["pass"] else "FAIL")
    OUT.mkdir(exist_ok=True)
    (OUT / ("instrument_smoke.json" if books else "instrument.json")).write_text(json.dumps(out, indent=1) + "\n")
    return 0 if out["pass"] else 1


def smoke() -> int:
    """mechanics of the smoke run (seed 1, f14): instrument checks of the sidecar only; P&L not read"""
    mk.BOOKS["MXsmoke"] = (SMOKE, 1)
    t, ev = M1.trades("MXsmoke"), _events("MX1m_s1")
    t = t[t.fold_id == "f14"]
    r = {"trades": int(len(t)), "folds_bad_log": _log_bad("MXsmoke", "wf", _key_for("wf", 1)), **_mech(t, ev),
         "events": pd.Series([e["event"] for v in ev.values() for e in v]).value_counts().to_dict()}
    print(json.dumps(r))
    OUT.mkdir(exist_ok=True)
    (OUT / "smoke.json").write_text(json.dumps(r, indent=1) + "\n")
    return 0


def _pct(w: pd.DataFrame) -> dict:
    from research.venue_kraken.tiers import YEARS

    return {e: round(100 * float(w.net[w.era == e].sum()) / GC.WALLET / YEARS[e], 2) for e in HO.H}


def _y22(w: pd.DataFrame) -> dict:
    q = {f: round(100 * float(w.net[w.fold_id == f].sum()) / GC.WALLET, 2) for f in Y.Q}
    eq = pd.concat([pd.Series([GC.WALLET]), (w.sort_values("close_date").net.cumsum() + GC.WALLET).reset_index(drop=True)])
    dd = round(float(-100 * (eq / eq.cummax() - 1).min()), 2)
    return {"quarters": q, "y2022": round(sum(q.values()), 2), "chained_dd": dd, "risk_met": bool(sum(q.values()) >= -15 and dd <= 25)}


def _f15(w: pd.DataFrame) -> dict:
    tot = 100 * float(w.net.sum()) / F.WALLET
    eq = pd.concat([pd.Series([F.WALLET]), (w.sort_values("close_date").net.cumsum() + F.WALLET).reset_index(drop=True)])
    return {"total_pct": round(tot, 2), "max_dd": round(float(-100 * (eq / eq.cummax() - 1).min()), 2)}


def _diag(t: pd.DataFrame, ev: dict) -> dict:
    """how the posts did: maker share by exit reason, price vs the decision close, minutes resting"""
    rows = []
    for (p, o), r in zip(zip(t.pair, t.open_date), t.exit_reason):
        es = ev.get((p, o.isoformat()), [])
        ps = [e for e in es if e["event"] == "post"]
        if not ps:
            continue
        fi = [e for e in es if e["event"] == "fill"]
        fb = [e for e in es if e["event"] == "fallback_fill"]
        fill = fi[-1] if fi else (fb[-1] if fb else None)
        # the post that became the order (earlier posts were refused by the 1-hour rule and placed no order)
        pt = fi[-1]["order_time"] if fi else next((e["post_time"] for e in reversed(es) if e["event"] == "fallback"), None)
        post = next((e for e in ps if e["time"] == pt), ps[-1])
        rows.append({"reason": r, "maker": bool(fi), "fallback": bool(fb) and not fi,
                     "vs_close_bp": None if fill is None else 1e4 * (fill["price"] / post["close"] - 1),
                     "minutes": None if fill is None else (pd.Timestamp(fill["at"]) - pd.Timestamp(post["time"])).total_seconds() / 60})
    d = pd.DataFrame(rows)
    if d.empty:
        return {}
    by = d.groupby("reason").agg(n=("maker", "size"), maker_share=("maker", "mean"))
    return {"by_reason": {k: {"n": int(v.n), "maker_share": round(float(v.maker_share), 3)} for k, v in by.iterrows()},
            "maker_fill_vs_close_bp_mean": round(float(d[d.maker].vs_close_bp.mean()), 2),
            "fallback_vs_close_bp_mean": round(float(d[d.fallback].vs_close_bp.mean()), 2) if d.fallback.any() else None,
            "maker_minutes_median": round(float(d[d.maker].minutes.median()), 1),
            "fallback_share": round(float(d.fallback.mean()), 3)}


def verdict() -> int:
    if not json.loads((OUT / "instrument.json").read_text())["pass"]:
        print("REFUSED: instrument failed -- INCONCLUSIVE, no P&L read")
        return 1
    from research.cash_hurdle.cash import add_floor

    res = {"basis": "1-minute detail. f00-f14 %/yr at a fixed 10k wallet; 2022 quarters on a fresh 10k wallet summed, drawdown "
                    "chained; f15 total over 90 days. Kraken tiers by the book's volume; in-bar maker entries and filled maker "
                    "exit posts pay maker, no spread; other legs taker + 2 bp.", "seeds": {}}
    for s in SEEDS:
        row = {}
        for p in BOOK:
            b, rb = BOOK[p].format(s=s), REF[p].format(s=s)
            t, ref, ev = M1.trades(b), M1.trades(rb), _events(b)
            w, wr = net(t, _xm(t, ev)), net(ref)
            assert np.allclose(wr.net.to_numpy(), O.net("HE2y22m_s1", ref).net.to_numpy()), "comparator net differs from opt1.net"
            f = {"wf": _pct, "y22": _y22, "f15": _f15}[p]
            row[p] = {"MX": f(w), "HE2+S25": f(wr), "trades": [int(len(t)), int(len(ref))], "diag": _diag(t, ev),
                      "exit_maker_share_all": round(float(w.exit_maker.mean()), 4)}
        wf = row["wf"]
        row["gain"] = {e: round(wf["MX"][e] - wf["HE2+S25"][e], 2) for e in HO.H}
        row["beats_both_halves"] = all(v > 0 for v in row["gain"].values())
        row["risk_met_2022"] = row["y22"]["MX"]["risk_met"]
        res["seeds"][str(s)] = row
    mean = {e: round(float(np.mean([res["seeds"][str(s)]["wf"]["MX"][e] for s in SEEDS])), 2) for e in HO.H}
    mref = {e: round(float(np.mean([res["seeds"][str(s)]["wf"]["HE2+S25"][e] for s in SEEDS])), 2) for e in HO.H}
    kept = all(res["seeds"][str(s)]["beats_both_halves"] and res["seeds"][str(s)]["risk_met_2022"] for s in SEEDS)
    res.update(seed_mean={"MX": mean, "HE2+S25": mref, "gain": {e: round(mean[e] - mref[e], 2) for e in HO.H}},
               cash_floor={"MX": add_floor(mean), "HE2+S25": add_floor(mref)},
               worthwhile=all(v > 10 for v in mean.values()), tier="KEPT" if kept else "DROPPED",
               candidate="HE2+S25+MX" if kept else "HE2+S25")
    (OUT / "verdict.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: res[k] for k in ("seed_mean", "tier", "candidate")}))
    for s in SEEDS:
        r = res["seeds"][str(s)]
        print(s, "gain", r["gain"], "2022", r["y22"]["MX"]["y2022"], r["y22"]["MX"]["chained_dd"], "vs", r["y22"]["HE2+S25"]["y2022"],
              "f15", r["f15"]["MX"]["total_pct"], "vs", r["f15"]["HE2+S25"]["total_pct"])
    return 0


if __name__ == "__main__":
    a = sys.argv[1]
    raise SystemExit({"build": build, "keys": keys, "smoke": smoke, "check": check, "verdict": verdict}[a]())
