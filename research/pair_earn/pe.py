"""097 step 1 of the Kraken pair universe (research/pair_earn/preregistration.json; NNNC/_uni_model.py).

    PYTHONPATH=.:evaluation:NNNC ../../.venv/bin/python -m research.pair_earn.pe build|keys|run SEED|check|verdict
"""
from __future__ import annotations

import copy
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from evaluation import run_folds as RF
from research.kraken_mx import mx

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
DATA = mx.STRAT.parent / "data"
DD = "user_data/data/kraken_universe_usdt"
PARENT = "NNNC_CS_ARO_KN_G03_CHE2S25"
CLS = PARENT + "U"
BASE_CFG = "user_data/strategies/config/config_wf_krk_mk.json"
SRC = {1: "kn_he2s25_1m", 2: "kn_he2s25_1m_2"}
RID = {1: "kn_he2s25u", 2: "kn_he2s25u_2"}
REF = {1: "S251m_s1", 2: "S251m_s2"}
SLOTS, WALLET = 30, 60000
ERAS = ("early", "late")
mx.mk.BOOKS.update({f"HE2S25U_s{s}": (RID[s], s) for s in RID})
sys.path.insert(0, str(mx.NNNC))
from _uni_model import trained_pairs  # noqa: E402

CURRENT = trained_pairs(BASE_CFG)


def _cfg(fid: str) -> str:
    return f"user_data/strategies/config/config_wf_krk_uni_{fid}.json"


def _pairs() -> dict:
    u = json.loads((mx.STRAT / "research" / "venue_kraken" / "universe_stage1.json").read_text())["folds"]
    return {f: CURRENT + sorted(f"{s}/USDT" for s in v["eligible"] if f"{s}/USDT" not in CURRENT) for f, v in u.items()}


def build() -> int:
    dd = mx.ROOT / DD
    dd.mkdir(exist_ok=True)
    P = _pairs()
    for s in sorted({p.split("/")[0] for v in P.values() for p in v} | {"BTC", "ETH"}):
        src, dst = DATA / "kraken_universe" / f"{s}_USD-15m.feather", dd / f"{s}_USDT-15m.feather"
        if not src.is_file():
            raise FileNotFoundError(src)
        if not dst.is_symlink():
            dst.symlink_to(Path("..") / "kraken_universe" / src.name)
    base = json.loads("\n".join(x for x in (mx.ROOT / BASE_CFG).read_text().splitlines() if not x.lstrip().startswith("//")))
    for f, pairs in P.items():
        c = copy.deepcopy(base)
        c.update(max_open_trades=SLOTS, dry_run_wallet=WALLET, datadir=DD)
        c["exchange"]["pair_whitelist"] = pairs
        line = f'"datadir": "{DD}",'
        txt = json.dumps(c, indent=2)
        assert line in txt
        (mx.ROOT / _cfg(f)).write_text(txt.replace(line, line + "  // noqa: AGT005 regime/run_arm.py passes this as --datadir") + "\n")
    (mx.NNNC / f"{CLS}.py").write_text(
        "# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301\n# type: ignore\n"
        f'"""{CLS}: 097, HE2+S25 on a wider pair list with the fold\'s existing weights (research/pair_earn/pe.py; GENERATED)."""\n'
        "import sys\nfrom pathlib import Path\n\nsys.path.append(str(Path(__file__).parent))\n\n"
        f"from _uni_model import UniverseModelMixin  # noqa: E402\nfrom {PARENT} import {PARENT}  # noqa: E402\n\n\n"
        f"class {CLS}(UniverseModelMixin, {PARENT}):\n    UM_TRAINED_CONFIG = {BASE_CFG!r}\n"
        f"    MODEL_KEY_IGNORED = UniverseModelMixin.MODEL_KEY_IGNORED + {PARENT}.MODEL_KEY_IGNORED\n"
        f"    MODEL_KEY_METHODS_IGNORED = UniverseModelMixin.MODEL_KEY_METHODS_IGNORED + {PARENT}.MODEL_KEY_METHODS_IGNORED\n")
    d = json.loads((mx.NNNC / f"{PARENT}.json").read_text())
    d["strategy_name"] = CLS
    (mx.NNNC / f"{CLS}.json").write_text(json.dumps(d, indent=4) + "\n")
    for s, r in RID.items():
        q = copy.deepcopy(mx.GC._plan(SRC[s]))
        q.update(run_id=r, base_strategy=CLS, derived_from=SRC[s], config=BASE_CFG,
                 note="097: per-fold configs config_wf_krk_uni_fNN.json; run with research.pair_earn.pe, not run_folds")
        for f in q["folds"]:
            f.update(strategy_class=f"{CLS}_{f['fold_id']}", arm_tag=f"{r}_{f['fold_id']}", status="planned", config=_cfg(f["fold_id"]))
        mx.GC._write(r, q)
    print("built; new pairs per fold", {f: len(v) - len(CURRENT) for f, v in P.items()})
    return 0


def keys() -> int:
    bad = [(s, f) for s in RID for f in mx.GC.ALL if mx.GT._key(RID[s], f, s) != mx.GC._expected_key("g03", s, f)
           or not (mx.STRAT / "saved_data" / "models" / mx.GC._expected_key("g03", s, f)).is_dir()]
    print("folds whose weights are not g03's:", bad or "none")
    return 1 if bad else 0


def run(seed: int) -> int:
    p = mx.GC._plan(RID[seed])
    blob = (mx.ROOT / p["params_snapshot"]).read_bytes()
    if hashlib.sha256(blob).hexdigest()[:16] != p["params_sha"]:
        raise SystemExit("params snapshot differs from the plan's")
    params = json.loads(blob)
    for f in mx.GC._tags(RID[seed], seed)["folds"]:
        fid = f["fold_id"]
        f["strategy_class"] += "" if seed == 1 else f"_s{seed}"
        rec = RF.arm_record(f)
        if rec and rec.get("returncode") == 0 and not rec.get("error"):
            print(fid, "already evaluated", flush=True)
            continue
        RF.generate_fold(f, CLS, "NNNC", params, threshold=(p.get("thresholds") or {}).get(fid),
                         guards=(p.get("guards") or {}).get(fid), seed=seed)
        rc = RF.evaluate_fold(f, _cfg(fid))
        rec = RF.arm_record(f)
        if rc or not rec or rec.get("returncode") != 0 or rec.get("error"):
            print(f"{fid}: *** failed rc={rc}", flush=True)
            return 1
        print(fid, "trades", rec.get("n_trades"), flush=True)
    return 0


def _peak_open(t: pd.DataFrame) -> int:
    e = sorted([(x, 1) for x in t.open_date] + [(x, 0) for x in t.close_date], key=lambda r: (r[0], r[1]))
    n = m = 0
    for _, k in e:
        n += 1 if k else -1
        m = max(m, n)
    return m


def check() -> int:
    P, out, ok_all = _pairs(), {}, True
    for s, r in RID.items():
        t, ref = mx.M1.trades(f"HE2S25U_s{s}"), mx.M1.trades(REF[s])
        bad = []
        for f in mx.GC._tags(r, s)["folds"]:
            fid = f["fold_id"]
            log = Path(f"/tmp/wf_arm_{f['arm_tag']}.log")
            txt = log.read_text(errors="ignore") if log.exists() else ""
            k = mx.GC._expected_key("g03", s, fid)
            real = (mx.STRAT / "saved_data" / "models" / k).resolve()
            missing = [p for p in P[fid] if re.search(rf"No history for {re.escape(p)}\b|{re.escape(p)}, spot, 15m, data (?:starts|ends)", txt)]
            if (f"Using config: {_cfg(fid)} ..." not in txt or f"Using data directory: {DD} ..." not in txt or missing
                    or not (f"saved_data/models/{k}/" in txt or f"MLX model loaded: {real}/" in txt)):
                bad.append([fid, missing])
        cur = set(map(tuple, t[t.pair.isin(CURRENT)][["pair", "open_date"]].to_numpy()))
        want = set(map(tuple, ref[["pair", "open_date"]].to_numpy()))
        d = {"trades": len(t), "new_pair_trades": int((~t.pair.isin(CURRENT)).sum()), "folds_bad_log": bad,
             "zero_trade_folds": sorted(set(mx.GC.ALL) - set(t.fold_id.unique())), "peak_open": _peak_open(t),
             "current_entries_kept": round(len(cur & want) / len(want), 4),
             "off_list": int(sum(p not in P[f] for p, f in zip(t.pair, t.fold_id)))}
        d["pass"] = bool(not bad and not d["zero_trade_folds"] and d["peak_open"] < SLOTS and d["current_entries_kept"] >= 0.85
                         and d["off_list"] == 0)
        ok_all &= d["pass"]
        out[f"s{s}"] = d
        print(s, json.dumps(d))
    out["pass"] = bool(ok_all)
    (OUT / "instrument.json").write_text(json.dumps(out, indent=1) + "\n")
    print("instrument", "PASS" if ok_all else "FAIL")
    return 0 if ok_all else 1


def _net(t: pd.DataFrame) -> pd.DataFrame:
    """mx.net's rule (maker entry if filled in its own bar, taker exit) with the month's tier from the current pairs only"""
    from research.venue_kraken.tiers import BT_FEE, SPREAD, tier

    w = t.copy()
    w["stake"] = w.stake_amount.astype(float)
    w["new"] = ~w.pair.isin(CURRENT)
    m = pd.to_datetime(w.open_date, utc=True).dt.tz_localize(None).dt.to_period("M")
    vol = (2 * w.stake).where(~w.new, 0.0).groupby(m).sum()
    vol = vol.reindex(pd.period_range(vol.index.min(), vol.index.max(), freq="M"), fill_value=0.0)
    prev = vol.shift(1)
    prev.iloc[0] = vol.iloc[0]
    T = {k: tier(v) for k, v in prev.items()}
    mk_, tk = m.map(lambda x: T[x]["maker"]).astype(float), m.map(lambda x: T[x]["taker"]).astype(float)
    em = w.entry_first_bar.astype(bool)
    w["net"] = w.profit_abs - w.stake * (np.where(em, mk_, tk) + tk - 2 * BT_FEE) - w.stake * SPREAD * ((~em).astype(int) + 1)
    return w


def verdict() -> int:
    if not json.loads((OUT / "instrument.json").read_text())["pass"]:
        print("REFUSED: instrument failed -- INCONCLUSIVE, no P&L read")
        return 1
    from research.venue_kraken.tiers import YEARS

    u = 100 / 10000
    res, by, pos = {"basis": "%/yr per 10,000 of wallet, Kraken net, 15-minute candles, no maker exits", "seeds": {}}, {}, True
    for s in RID:
        w = _net(mx.M1.trades(f"HE2S25U_s{s}"))
        r = {}
        for e in ERAS:
            r[e] = {}
            for name, g in (("new", w[(w.era == e) & w.new]), ("current", w[(w.era == e) & ~w.new])):
                wk = g.groupby(pd.to_datetime(g.open_date, utc=True).dt.tz_localize(None).dt.to_period("W")).net.sum().to_numpy()
                b = np.random.default_rng(97).choice(wk, (4000, len(wk))).sum(1)
                per = g.groupby("pair").net.sum()
                r[e][name] = {"pct_per_year": round(float(g.net.sum()) * u / YEARS[e], 2), "trades": len(g),
                              "net_per_1000_staked": round(1000 * float(g.net.sum() / g.stake.sum()), 2),
                              "median_stake": round(float(g.stake.median()), 1), "boot_share_above_0": round(float((b > 0).mean()), 3),
                              "pairs_above_0": f"{int((per > 0).sum())}/{len(per)}"}
                if name == "new":
                    by.setdefault(e, []).append(per * u / YEARS[e])
            pos &= r[e]["new"]["pct_per_year"] > 0
        res["seeds"][f"s{s}"] = r
    res["new_by_pair_seed_mean"], res["new_without_best_pair"] = {}, {}
    for e in ERAS:
        m = pd.concat(by[e], axis=1).fillna(0.0).mean(axis=1).sort_values(ascending=False)
        res["new_by_pair_seed_mean"][e] = {p: round(float(v), 2) for p, v in m.items()}
        res["new_without_best_pair"][e] = round(float(m.iloc[1:].sum()), 2)
    res["verdict"] = "EARNS" if pos and min(res["new_without_best_pair"].values()) > 0 else "NOTHING_TO_SELECT"
    (OUT / "verdict.json").write_text(json.dumps(res, indent=1) + "\n")
    print(res["verdict"], "without best pair", res["new_without_best_pair"])
    for s, r in res["seeds"].items():
        for e in ERAS:
            print(s, e, json.dumps(r[e]))
    return 0


if __name__ == "__main__":
    a = sys.argv[1:]
    raise SystemExit(run(int(a[1])) if a[0] == "run" else {"build": build, "keys": keys, "check": check, "verdict": verdict}[a[0]]())
