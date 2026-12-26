"""107 most volatile liquid Kraken pairs, with models retrained on the wide list (research/vol_pairs/preregistration.json).

    PYTHONPATH=.:evaluation:NNNC ../../.venv/bin/python -m research.vol_pairs.vp build|train SEED [FOLDS]|pick SEED|run SEED|check|verdict

One model per fold and seed is trained on the fold's wide list (097's: the current 10 plus the liquid pairs it does not
trade). Every book trades 10 pairs from that list with 10 slots and a 10,000 wallet:
  V10  the 10 most volatile, wide model      V10F the same list, existing model (trained on the current 10)
  C10W the current 10, wide model            C10  the current 10, existing model (the present book)
  R00-R09  10 random pairs of the wide list, wide model
"""
from __future__ import annotations

import copy
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from evaluation import run_folds as RF
from research.pair_earn import pe

mx = pe.mx
HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
CFG = HERE / "cfg"                                   # generated from lists.json, not committed
SRC = "kn_cs_aro_g03"
TRAIN = "NNNC_CS_ARO_KN_G03"
WIDE, FROZEN = f"{pe.PARENT}VP", pe.CLS
RND = [f"R{k:02d}" for k in range(10)]
BOOKS = ["V10", "V10F", "C10W", "C10", *RND]
SEEDS, ERAS, ALL = (1, 2), pe.ERAS, list(mx.GC.ALL)
mx.mk.BOOKS.update({f"{b}_s{s}": (f"vp_{b.lower()}", s) for b in BOOKS for s in SEEDS})


def _sfx(s: int) -> str:
    return "" if s == 1 else f"_s{s}"


def _volatility(pair: str, start: pd.Timestamp) -> float:
    """annualised daily volatility over the 90 days before the fold's test start"""
    c = pd.read_feather(pe.DATA / "kraken_universe" / f"{pair.split('/')[0]}_USD-15m.feather", columns=["date", "close"])
    c = c.set_index("date").close
    c = c[(c.index < start) & (c.index >= start - pd.Timedelta("90D"))].resample("1D").last()
    if len(c) < 85:
        raise SystemExit(f"REFUSED: {pair} has {len(c)} days before {start}")
    return float(np.log(c).diff().std() * np.sqrt(365) * 100)


def _lists() -> dict:
    return json.loads((HERE / "lists.json").read_text())


def _cfg(book: str, fid: str) -> str:
    b = "V10" if book == "V10F" else "C10" if book == "C10W" else book
    return f"user_data/strategies/research/vol_pairs/cfg/{b.lower()}_{fid}.json"


def build() -> int:
    P, src = pe._pairs(), mx.GC._plan(SRC)
    lists = {}
    for f in src["folds"]:
        fid = f["fold_id"]
        vol = {p: round(_volatility(p, pd.Timestamp(f["test_start"], tz="UTC")), 1) for p in P[fid]}
        lists[fid] = {"wide": P[fid], "volatility": vol, "V10": sorted(sorted(vol, key=lambda p: (-vol[p], p))[:10]), "C10": pe.CURRENT,
                      **{r: sorted(np.random.default_rng([107, k, int(fid[1:])]).choice(P[fid], 10, replace=False).tolist())
                         for k, r in enumerate(RND)}}
    (HERE / "lists.json").write_text(json.dumps(lists, indent=1) + "\n")
    CFG.mkdir(exist_ok=True)
    base = json.loads("\n".join(x for x in (mx.ROOT / pe.BASE_CFG).read_text().splitlines() if not x.lstrip().startswith("//")))
    for fid, v in lists.items():
        for b in ("V10", "C10", *RND):
            c = copy.deepcopy(base)
            c["datadir"] = pe.DD
            c["exchange"]["pair_whitelist"] = v[b]
            assert c["max_open_trades"] == 10 and c["dry_run_wallet"] == 10000
            (mx.ROOT / _cfg(b, fid)).write_text(json.dumps(c, indent=2) + "\n")
    cfgs = {f["train_timerange"]: pe._cfg(f["fold_id"]) for f in src["folds"]}
    from pprint import pformat

    (mx.NNNC / f"{WIDE}.py").write_text(
        "# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301\n# type: ignore\n"
        f'"""{WIDE}: 107, HE2+S25 with weights trained on the fold\'s wide pair list (research/vol_pairs/vp.py; GENERATED)."""\n'
        "import sys\nfrom pathlib import Path\n\nsys.path.append(str(Path(__file__).parent))\n\n"
        f"from _uni_model import UniverseModelMixin  # noqa: E402\nfrom {pe.PARENT} import {pe.PARENT}  # noqa: E402\n\n"
        f"TRAINED = {pformat(cfgs)}\n\n\n"
        f"class {WIDE}(UniverseModelMixin, {pe.PARENT}):\n"
        f"    MODEL_KEY_IGNORED = UniverseModelMixin.MODEL_KEY_IGNORED + {pe.PARENT}.MODEL_KEY_IGNORED\n"
        f"    MODEL_KEY_METHODS_IGNORED = UniverseModelMixin.MODEL_KEY_METHODS_IGNORED + {pe.PARENT}.MODEL_KEY_METHODS_IGNORED\n\n"
        "    def get_model_path(self) -> str:\n        self.UM_TRAINED_CONFIG = TRAINED[self.MODEL_TRAIN_TIMERANGE]\n"
        "        return super().get_model_path()\n")
    d = json.loads((mx.NNNC / f"{pe.PARENT}.json").read_text())
    d["strategy_name"] = WIDE
    (mx.NNNC / f"{WIDE}.json").write_text(json.dumps(d, indent=4) + "\n")
    for b in BOOKS:
        q = copy.deepcopy(mx.GC._plan(pe.SRC[1]))
        for k in ("thresholds", "threshold_picks"):
            q.pop(k, None)
        q.update(run_id=f"vp_{b.lower()}", base_strategy=FROZEN if b in ("V10F", "C10") else WIDE, derived_from=pe.SRC[1], config=pe.BASE_CFG,
                 note="107: per-fold configs and thresholds; run with research.vol_pairs.vp, not run_folds")
        for f in q["folds"]:
            f.update(strategy_class=f"{q['base_strategy']}_{f['fold_id']}", arm_tag=f"vp_{b.lower()}_{f['fold_id']}", status="planned",
                     config=_cfg(b, f["fold_id"]))
        mx.GC._write(q["run_id"], q)
    print("built", {f: (len(v["wide"]), len(set(v["V10"]) - set(pe.CURRENT))) for f, v in lists.items()}, "(wide list, new pairs in V10)")
    return 0


def _train_fold(fid: str, s: int) -> dict:
    f = next(copy.deepcopy(x) for x in mx.GC._plan(SRC)["folds"] if x["fold_id"] == fid)
    cls = f"{TRAIN}VP_{fid}{_sfx(s)}"
    return {**f, "strategy_class": cls, "model_dir": f"user_data/strategies/saved_data/{cls}"}


def _loc(fid: str, s: int):
    """where the wide model of this fold and seed lives (the same lookup the harness uses)"""
    from evaluation.fingerprint import load_config
    from Framework import ModelKey as MK

    f = _train_fold(fid, s)
    base = RF._load_strategy_class(TRAIN)
    pinned = type(f["strategy_class"], (base,), {"MODEL_TRAIN_TIMERANGE": f["train_timerange"], "MODEL_SEED": s, "__module__": base.__module__})
    return MK.locate_for(pinned, load_config(mx.ROOT / pe._cfg(fid)), f["strategy_class"])


def _params(p: dict) -> dict:
    blob = (mx.ROOT / p["params_snapshot"]).read_bytes()
    if hashlib.sha256(blob).hexdigest()[:16] != p["params_sha"]:
        raise SystemExit("params snapshot differs from the plan's")
    return json.loads(blob)


def train(s: int, folds: list) -> int:
    src = mx.GC._plan(SRC)
    old = {mx.GC._expected_key("g03", k, f) for k in SEEDS for f in ALL}
    for fid in folds:
        loc = _loc(fid, s)
        if f"{loc.prefix}__{loc.hash}" in old:
            raise SystemExit(f"REFUSED: {fid} resolves to an existing g03 model")
        if loc.kind != "absent":
            print(fid, "seed", s, "already trained", flush=True)
            continue
        f, t0 = _train_fold(fid, s), pd.Timestamp.now()
        RF.generate_fold(f, TRAIN, "NNNC", _params(src), threshold=src["thresholds"][fid], seed=s)
        RF.train_fold(f, "NNNC", s, pe._cfg(fid))
        if _loc(fid, s).kind == "absent":
            print(f"*** {fid} seed {s}: no model after training; see /tmp/wf_train_{f['strategy_class']}.log", flush=True)
            return 1
        print(f"{pd.Timestamp.now():%H:%M} {fid} seed {s} trained in {(pd.Timestamp.now() - t0).seconds / 60:.1f} min", flush=True)
    return 0


def pick(s: int) -> int:
    """agree threshold per fold: half of the entry-run starts in the wide list's own training tails"""
    import pick_threshold as PT
    from research.label_screen.pick import p_buy
    from research.width_relative import pick as WP

    orig, dd = PT._load_fold_context, mx.ROOT / pe.DD

    def ctx(cls, family, config):
        strat, cfg = orig(cls, family, config)
        cfg["datadir"] = strat.config["datadir"] = dd
        return strat, cfg

    PT._load_fold_context = ctx
    src, out = mx.GC._plan(SRC), {}
    for fid in ALL:
        if _loc(fid, s).kind == "absent":
            raise SystemExit(f"REFUSED: {fid} seed {s} has no model")
        f = _train_fold(fid, s)
        frames, _ = WP._frames({"folds": [f], "family": "NNNC", "config": pe._cfg(fid)}, fid, 0.0)
        score = np.concatenate([p_buy(x[list(WP.PROB)].to_numpy())[WP.run_starts(x["enter_long"].fillna(0).to_numpy() == 1)] for x in frames.values()])
        t, a = WP.threshold_for_share(score, 0.5)
        out[fid] = {"threshold": round(float(t), 4), "achieved": round(float(a), 4), "run_starts": int(len(score)), "pairs": len(frames),
                    "existing_model": src["thresholds"][fid]}
        print(fid, out[fid], flush=True)
    (OUT / f"thresholds_s{s}.json").write_text(json.dumps(out, indent=1) + "\n")
    return 0


def run(s: int) -> int:
    th = {k: v["threshold"] for k, v in json.loads((OUT / f"thresholds_s{s}.json").read_text()).items()}
    for b in BOOKS:
        p = mx.GC._plan(f"vp_{b.lower()}")
        old = p["base_strategy"] == FROZEN
        T = mx.GC._plan(pe.SRC[s])["thresholds"] if old else th
        n = 0
        for f in mx.GC._tags(p["run_id"], s)["folds"]:
            fid = f["fold_id"]
            f["strategy_class"] += _sfx(s)
            rec = RF.arm_record(f)
            if not (rec and rec.get("returncode") == 0 and not rec.get("error")):
                RF.generate_fold(f, p["base_strategy"], "NNNC", _params(p), threshold=T[fid], seed=s)
                rc = RF.evaluate_fold(f, _cfg(b, fid))
                rec = RF.arm_record(f)
                if rc or not rec or rec.get("returncode") != 0 or rec.get("error"):
                    print(f"*** {b} {fid} seed {s} failed rc={rc}", flush=True)
                    return 1
            n += rec.get("n_trades") or 0
        print(f"{pd.Timestamp.now():%H:%M} {b} seed {s}: {n} trades", flush=True)
    return 0


def _keyset(t: pd.DataFrame) -> set:
    return set(zip(t.pair, t.open_date))


def check() -> int:
    L, out, ok = _lists(), {"books": {}}, True
    wide = {(f, s): f"{(x := _loc(f, s)).prefix}__{x.hash}" for f in ALL for s in SEEDS}
    old = {(f, s): mx.GC._expected_key("g03", s, f) for f in ALL for s in SEEDS}
    out["wide_keys_distinct"] = len(set(wide.values()) | set(old.values())) == 60
    out["bad_training_logs"] = []
    for f in ALL:
        for s in SEEDS:
            log = Path(f"/tmp/wf_train_{_train_fold(f, s)['strategy_class']}.log")
            txt = log.read_text(errors="ignore") if log.exists() else ""
            if f"Using data directory: {pe.DD} ..." not in txt or f"Using config: {pe._cfg(f)} ..." not in txt:
                out["bad_training_logs"].append([f, s])
    th = {s: json.loads((OUT / f"thresholds_s{s}.json").read_text()) for s in SEEDS}
    out["thresholds_ok"] = all(0.45 <= v["achieved"] <= 0.55 and v["pairs"] == len(L[f]["wide"]) for s in SEEDS for f, v in th[s].items())
    T = {b: mx.M1.trades(b) for b in (f"{x}_s{s}" for x in BOOKS for s in SEEDS)}
    for b, t in T.items():
        name, s = b.split("_s")[0], int(b[-1])
        lst = "V10" if name == "V10F" else "C10" if name == "C10W" else name
        keys = old if name in ("V10F", "C10") else wide
        bad = []
        for f in mx.GC._tags(f"vp_{name.lower()}", s)["folds"]:
            fid, log = f["fold_id"], Path(f"/tmp/wf_arm_{f['arm_tag']}.log")
            txt, k = log.read_text(errors="ignore") if log.exists() else "", keys[(f["fold_id"], s)]
            real = (mx.STRAT / "saved_data" / "models" / k).resolve()
            if (f"Using config: {_cfg(name, fid)} ..." not in txt or f"Using data directory: {pe.DD} ..." not in txt
                    or not (f"saved_data/models/{k}/" in txt or f"MLX model loaded: {real}/" in txt)):
                bad.append(fid)
        d = {"trades": len(t), "bad_logs": bad, "zero_trade_folds": sorted(set(ALL) - set(t.fold_id)),
             "off_list": int(sum(p not in L[f][lst] for p, f in zip(t.pair, t.fold_id))), "peak_open": pe._peak_open(t)}
        d["pass"] = not bad and not d["off_list"] and d["peak_open"] <= 10 and (name in RND or not d["zero_trade_folds"])
        ok &= d["pass"]
        out["books"][b] = d
    for s in SEEDS:
        ref = _keyset(mx.M1.trades(pe.REF[s]))
        c, cw, v, vf = (_keyset(T[f"{b}_s{s}"]) for b in ("C10", "C10W", "V10", "V10F"))
        out[f"entries_s{s}"] = {"C10_keeps_recorded_book": round(len(c & ref) / len(ref), 4), "C10W_vs_C10": round(len(c & cw) / len(c | cw), 4),
                                "V10_vs_V10F": round(len(v & vf) / len(v | vf), 4)}
        ok &= out[f"entries_s{s}"]["C10_keeps_recorded_book"] >= 0.85 and min(list(out[f"entries_s{s}"].values())[1:]) >= 0.85
    out["pass"] = bool(ok and out["wide_keys_distinct"] and not out["bad_training_logs"] and out["thresholds_ok"])
    (OUT / "instrument.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "books"}, indent=1))
    print("books failing", [b for b, d in out["books"].items() if not d["pass"]], "\ninstrument", "PASS" if out["pass"] else "FAIL")
    return 0 if out["pass"] else 1


def verdict() -> int:
    if not json.loads((OUT / "instrument.json").read_text())["pass"]:
        print("REFUSED: instrument failed -- INCONCLUSIVE, no P&L read")
        return 1
    from research.cash_hurdle.cash import add_floor
    from research.venue_kraken.tiers import YEARS

    W = {(b, s): mx.net(mx.M1.trades(f"{b}_s{s}")) for b in BOOKS for s in SEEDS}
    pct = {b: {e: [round(100 * float(W[b, s].loc[W[b, s].era == e, "net"].sum()) / 10000 / YEARS[e], 2) for s in SEEDS] for e in ERAS} for b in BOOKS}
    mean = {b: {e: round(float(np.mean(v)), 2) for e, v in r.items()} for b, r in pct.items()}
    rank = {e: int(sum(mean["V10"][e] > mean[r][e] for r in RND)) for e in ERAS}

    def pairs(b: str, e: str) -> pd.Series:
        return pd.concat([W[b, s].loc[W[b, s].era == e].groupby("pair").net.sum() for s in SEEDS], axis=1).fillna(0).mean(axis=1) / 100 / YEARS[e]

    def part(b: str) -> dict:
        r = {}
        for e in ERAS:
            g = pd.concat([W[b, s][W[b, s].era == e] for s in SEEDS])
            pp = pairs(b, e).sort_values(ascending=False)
            r[e] = {"trades_per_seed": round(len(g) / 2), "net_per_1000_staked": round(1000 * float(g.net.sum() / g.stake.sum()), 2),
                    "median_stake": round(float(g.stake.median())), "agree_share": round(float(g.enter_tag.astype(str).str.endswith(":agree").mean()), 3),
                    "without_best_pair": round(float(pp.iloc[1:].sum()), 2), "by_pair": pp.round(2).to_dict()}
        r["by_fold_pct"] = {f: round(float(np.mean([W[b, s].loc[W[b, s].fold_id == f, "net"].sum() for s in SEEDS])) / 100, 2) for f in ALL}
        eq = [(lambda q: float(((np.maximum.accumulate(q) - q) / np.maximum.accumulate(q)).max() * 100))
              (10000 + np.concatenate([[0], np.cumsum(W[b, s].sort_values("close_date").net.to_numpy())])) for s in SEEDS]
        r["drawdown_pct"] = [round(x, 1) for x in eq]
        return r

    beats = all(pct["V10"][e][i] > pct[c][e][i] for c in ("C10", "C10W") for e in ERAS for i in (0, 1))
    v = "DROPPED" if not beats or min(rank.values()) < 8 else "KEPT_STRONG" if min(rank.values()) == 10 else "KEPT"
    res = {"basis": "%/yr of a 10,000 wallet, Kraken net, 15-minute candles, HE2+S25, no maker exits", "verdict": v, "per_seed": pct, "seed_mean": mean,
           "V10_beats_both_current_books_everywhere": beats, "random_lists_beaten_of_10": rank,
           "random_sorted": {e: sorted(mean[r][e] for r in RND) for e in ERAS},
           "retraining_effect": {e: {"V10": round(mean["V10"][e] - mean["V10F"][e], 2), "C10": round(mean["C10W"][e] - mean["C10"][e], 2)} for e in ERAS},
           "cash_floor": {b: add_floor(dict(mean[b]), basis="seed mean, 10,000 wallet") for b in ("V10", "C10")},
           "detail": {b: part(b) for b in ("V10", "V10F", "C10W", "C10")}}
    (OUT / "verdict.json").write_text(json.dumps(res, indent=1, default=str) + "\n")
    print(json.dumps({k: x for k, x in res.items() if k != "detail"}, indent=1, default=str))
    return 0


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "train":
        raise SystemExit(train(int(a[1]), a[2].split(",") if len(a) > 2 else ALL))
    raise SystemExit({"pick": pick, "run": run}[a[0]](int(a[1])) if a[0] in ("pick", "run")
                     else {"build": build, "check": check, "verdict": verdict}[a[0]]())
