"""f15 blind fold for the kept candidates (research/forward_f15/preregistration.json): one walk-forward fold,
train 2021-01-01 .. 2026-09-06 (train_timerange 20210101-20260907, the books' own unpurged pattern), test
2026-09-07 .. 2026-12-06 (90 days), seeds 1 and 2.

  Kraken  : g03 (NNNC_CS_ARO_KN_G03) vs g02 (NNNC_CS_ARO_KN) + 10 random-sizing placebos per seed on g03
  binance.us: cs_aro vs the model-free width book w_free; all3k (cs_aro_all3k) vs cs_aro

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.forward_f15.f15 data     # Kraken archive + forward bars
    ... build            # classes (WIDTH_CUTS + f15 key), plans, placebo classes
    ... pick LABEL S     # agree threshold for f15 on the label's seed-S model (Kraken tail on kraken_f15) -> run plans
    ... keys             # model-key guard (after training)
    ... share S | check | verdict
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
STRAT = HERE.parents[1]
ROOT = STRAT.parents[1]
sys.path[:0] = [str(STRAT), str(STRAT / "evaluation"), str(STRAT / "NNNC")]
FOLDS = STRAT / "evaluation" / "folds"
NNNC = STRAT / "NNNC"
DATA = ROOT / "user_data" / "data"
KRK_ARCHIVE = DATA / "kraken_priced"
KRK_F15 = DATA / "kraken_f15"
FWD = DATA / "external" / "kraken" / "fwd15"
CFG_KRK = "user_data/strategies/config/config_wf_krk_f15.json"
TR = "20210101-20260907"
F15 = {"fold_id": "f15", "train_start": "2021-01-01", "train_end": "2026-09-06", "test_start": "2026-09-07",
       "test_end": "2026-12-06", "train_timerange": TR, "test_timerange": "20260907-20261206", "test_days": 90}
DATA_END = pd.Timestamp("2026-12-07", tz="UTC")              # bars written up to (excluding) this
YEARS = 90 / 365.25
WALLET = 10000
PL = [f"PL{k:02d}" for k in range(1, 11)]
SYMS = ("ZEC", "XRP", "SOL", "LINK", "NEAR", "AAVE", "AVAX", "LTC", "BCH", "DOT", "BTC", "ETH")
# the f15 width cut of the model books: fold i uses fold i-1's matched cut (research/train_window/rebuild.py causal
# map; NNNC_LS_CONTROL_SZ.WIDTH_CUTS are exactly these), so f15 takes f14's matched cut
MATCHED_F14 = json.loads((STRAT / "research/model_calibration/width_twin.json").read_text())["models"]["ARO"]["cuts"]["f14"]
# label -> (source plan, base class, f15 class, venue)
LABELS = {"cs_aro": ("cs_aro", "NNNC_CS_ARO", "NNNC_CS_ARO_F15", "bus"),
          "g03": ("kn_cs_aro_g03", "NNNC_CS_ARO_KN_G03", "NNNC_CS_ARO_KN_G03_F15", "krk"),
          "g02": ("kn_cs_aro", "NNNC_CS_ARO_KN", "NNNC_CS_ARO_KN_F15", "krk")}
EXTRA = {"all3k": ("cs_aro_all3k", "NNNC_CS_ARO_ALL3K", "NNNC_CS_ARO_ALL3K_F15", "bus"),
         "w_free": ("w_free", "NNNC_W_FREE", "NNNC_W_FREE_F15", "bus")}
BOOKS = {**{f"{l}_s{s}": (f"f15_{l}_{s}", s) for l in ("cs_aro", "g03", "g02", "all3k") for s in (1, 2)},
         "w_free": ("f15_w_free", 1),
         **{f"pl{k[2:]}_s{s}": (f"f15_g03_pl{k[2:]}", s) for k in PL for s in (1, 2)}}
OUT = HERE / "out"


def _plan(rid: str) -> dict:
    return json.loads((FOLDS / f"plan_{rid}.json").read_text())


def _write(rid: str, p: dict) -> None:
    (FOLDS / f"plan_{rid}.json").write_text(json.dumps(p, indent=1) + "\n")


# ---------------------------------------------------------------------------------------------------------- data
def data() -> int:
    """Kraken archive bars (<= 2026-09-30) + forward trade-built bars after, empty intervals filled as the archive
    converter does (zero volume at the previous close) -> user_data/data/kraken_f15; the archive part byte-equal."""
    acc = json.loads((STRAT / "research/venue_kraken/forward_check.json").read_text())
    if not all(v["status"] == "ACCEPTED" for v in acc.values()):
        raise SystemExit("REFUSED: forward bars not accepted on the archive overlap")
    KRK_F15.mkdir(exist_ok=True)
    man = {}
    for s in SYMS:
        a = pd.read_feather(KRK_ARCHIVE / f"{s}_USDT-15m.feather")
        a["date"] = pd.to_datetime(a["date"], utc=True)
        f = pd.read_feather(FWD / f"{s}USD_15.feather")
        f["date"] = pd.to_datetime(f["date"], utc=True)
        f = f[(f.date > a.date.max()) & (f.date < DATA_END)].set_index("date")
        idx = pd.date_range(a.date.max() + pd.Timedelta(minutes=15), DATA_END - pd.Timedelta(minutes=15), freq="15min", tz="UTC")
        present = f.index
        f = f.reindex(idx)
        f["close"] = f["close"].ffill().fillna(float(a.close.iloc[-1]))
        for c in ("open", "high", "low"):
            f[c] = f[c].fillna(f["close"])
        f["volume"] = f["volume"].fillna(0.0)
        f = f.rename_axis("date").reset_index()[["date", "open", "high", "low", "close", "volume"]]
        t = pd.concat([a[["date", "open", "high", "low", "close", "volume"]], f], ignore_index=True)
        t["date"] = t["date"].astype(a["date"].dtype)
        d = t.date.diff().dropna()
        if not (d == pd.Timedelta(minutes=15)).all():
            raise SystemExit(f"REFUSED: {s} bars not continuous")
        p = KRK_F15 / f"{s}_USDT-15m.feather"
        t.to_feather(p)
        back = pd.read_feather(p)
        if not back.iloc[:len(a)].reset_index(drop=True).equals(a[["date", "open", "high", "low", "close", "volume"]].reset_index(drop=True)):
            raise SystemExit(f"REFUSED: {s} archive part changed")
        man[s] = {"bars": int(len(t)), "archive_bars": int(len(a)), "forward_bars": int(len(f)),
                  "forward_filled": int(len(f) - len(present)), "last": str(t.date.max()),
                  "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
        print(s, json.dumps(man[s]))
    (KRK_F15 / "manifest.json").write_text(json.dumps(man, indent=1) + "\n")
    OUT.mkdir(exist_ok=True)
    (OUT / "data_manifest.json").write_text(json.dumps(man, indent=1) + "\n")
    src = (STRAT / "config/config_wf_krk.json").read_text()
    assert src.count('"datadir": "user_data/data/kraken_priced"') == 1
    (ROOT / CFG_KRK).write_text("// f15 blind fold (research/forward_f15/f15.py): config_wf_krk.json with datadir -> kraken_f15\n"
                                + src.replace('"datadir": "user_data/data/kraken_priced"', '"datadir": "user_data/data/kraken_f15"'))
    return 0


# --------------------------------------------------------------------------------------------------------- build
def w_free_cut() -> dict:
    """w_free's rule (research/train_window/width_free.py) for f15: k-th largest bb_width (k = ceil(S n)) over the
    candidate bars of the 90 days before 2026-09-07 (ARO_f13 + ARO_f14 signal tables pooled, as _free_cuts pools),
    gates at f14's params (the same params snapshot as every fold)."""
    from research.train_window import width_free as W

    t = pd.concat([W._sig("f13"), W._sig("f14")], ignore_index=True)
    t = t.assign(date=pd.to_datetime(t["date"], utc=True)).drop_duplicates(["date", "pair"])
    ts = pd.Timestamp(F15["test_start"], tz="UTC")
    w = t[(t.date >= ts - pd.Timedelta(days=W.TRAIL_DAYS)) & (t.date < ts)]
    c = np.sort(W._cands(w, "f14"))[::-1]
    k = math.ceil(W.S * len(c))
    return {"cut": float(c[k - 1]), "n": int(len(c)), "k": k, "S": W.S, "window": [str(w.date.min()), str(w.date.max())]}


CLS = '''# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""{base} for the f15 blind fold (research/forward_f15/f15.py; GENERATED): WIDTH_CUTS gains the f15 training
window's cut ({note}); nothing else differs (model key = {base}'s)."""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

from {base} import {base}  # noqa: E402


class {name}({base}):
    WIDTH_CUTS = {{**{base}.WIDTH_CUTS, {tr!r}: {cut!r}}}
'''


def _class(name: str, base: str, cut: float, note: str, body: str = "", params_from: str | None = None) -> None:
    (NNNC / f"{name}.py").write_text(CLS.format(name=name, base=base, tr=TR, cut=cut, note=note) + body)
    d = json.loads((NNNC / f"{params_from or base}.json").read_text())
    d["strategy_name"] = name
    (NNNC / f"{name}.json").write_text(json.dumps(d, indent=4) + "\n")


def _derive(rid: str, src_id: str, cls: str, config: str | None, note: str, thr: float | None) -> dict:
    from foldplan import validate_plan

    sp = _plan(src_id)
    p = {k: v for k, v in sp.items() if k not in ("folds", "note", "validated", "validation_errors", "thresholds",
                                                    "threshold_picks")}
    p.update(run_id=rid, base_strategy=cls, derived_from=src_id, data_end=F15["test_end"],
             note=f"f15 blind fold (research/forward_f15/preregistration.json): {note}")
    if config:
        p["config"] = config
    p["folds"] = [{**F15, "strategy_class": f"{cls}_f15", "model_dir": f"user_data/strategies/saved_data/{cls}_f15",
                   "arm_tag": f"{rid}_f15", "status": "planned"}]
    if thr is not None:
        p["thresholds"] = {"f15": thr}
    err = validate_plan(p)
    if err:
        raise SystemExit(f"REFUSED: {rid}: {err}")
    p["validated"], p["validation_errors"] = True, []
    _write(rid, p)
    return p


def build() -> int:
    wf = w_free_cut()
    OUT.mkdir(exist_ok=True)
    cuts = {"model_books": MATCHED_F14, "model_books_rule": "f14's matched cut (causal map: fold i uses fold i-1's)",
            "w_free": wf}
    (OUT / "cuts.json").write_text(json.dumps(cuts, indent=1) + "\n")
    print("cuts", json.dumps(cuts))
    for lab, (src, base, name, venue) in {**LABELS, **EXTRA}.items():
        cut = wf["cut"] if lab == "w_free" else MATCHED_F14
        _class(name, base, cut, "w_free rule" if lab == "w_free" else "f14's matched cut, causal")
        cfg = CFG_KRK if venue == "krk" else None
        thr14 = _plan(src).get("thresholds", {}).get("f14")
        if lab in LABELS:
            _derive(f"f15_{lab}_tr", src, name, cfg, f"{lab} TRAINING run (placeholder threshold = f14's; evaluation never read)", thr14)
            p = _derive(f"f15_{lab}_pick2", src, name, cfg, f"{lab} PICK ONLY, seed-2 classes", thr14)
            p["folds"][0].update(strategy_class=f"{name}_f15_s2", model_dir=f"{p['folds'][0]['model_dir']}_s2")
            _write(f"f15_{lab}_pick2", p)
        for s in (1, 2):
            if lab == "w_free" and s == 2:
                continue
            rid = f"f15_{lab}" + ("" if lab == "w_free" else f"_{s}")
            t = thr14 if lab == "w_free" else None
            _derive(rid, src, name, cfg, f"{lab} seed {s}" + ("; threshold = w_free's f14 (the width book does not size)"
                                                               if lab == "w_free" else "; threshold from pick") +
                    ("; run with --seed 2" if s == 2 else ""), t)
    # placebos: g03 f15 book, random agree at g03's realised f15 share (NNNC_CS_ARO_KN_G03_F15_PL_SHARE.py)
    _class("NNNC_CS_ARO_KN_G03_F15_PL", "NNNC_CS_ARO_KN_G03_PL", MATCHED_F14, "f14's matched cut, causal",
           '    SHARE_MODULE = "NNNC_CS_ARO_KN_G03_F15_PL_SHARE"\n', params_from="NNNC_CS_ARO_KN_G03")
    for k in PL:
        cls = f"NNNC_CS_ARO_KN_G03_F15_{k}"
        (NNNC / f"{cls}.py").write_text(
            "# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301\n# type: ignore\n"
            f'"""f15 g03 placebo seed {int(k[2:])} (research/forward_f15/f15.py; GENERATED)."""\n'
            "import sys\nfrom pathlib import Path\n\nsys.path.append(str(Path(__file__).parent))\n\n"
            "from NNNC_CS_ARO_KN_G03_F15_PL import NNNC_CS_ARO_KN_G03_F15_PL  # noqa: E402\n\n\n"
            f"class {cls}(NNNC_CS_ARO_KN_G03_F15_PL):\n    AGREE_SEED = {int(k[2:])}\n")
        d = json.loads((NNNC / "NNNC_CS_ARO_KN_G03.json").read_text())
        d["strategy_name"] = cls
        (NNNC / f"{cls}.json").write_text(json.dumps(d, indent=4) + "\n")
        _derive(f"f15_g03_pl{k[2:]}", "kn_cs_aro_g03", cls, CFG_KRK, "g03 random-sizing placebo; seed 2 via --seed 2",
                _plan("kn_cs_aro_g03")["thresholds"]["f14"])
    print("built")
    return 0


# ---------------------------------------------------------------------------------------------------------- pick
def _krk_context():
    import pick_threshold as P

    orig = P._load_fold_context

    def ctx(cls, family, config):
        strat, cfg = orig(cls, family, config)
        cfg["datadir"] = KRK_F15
        strat.config["datadir"] = KRK_F15
        return strat, cfg

    P._load_fold_context = ctx


def pick(label: str, seed: int) -> int:
    """the label's agree threshold for f15 (share 0.5 of the validation-tail width-book run starts, research/control_
    sizer/pick.py's rule) on its seed-S model; stored in f15_<label>_<S> (and f15_all3k_<S> for cs_aro)."""
    from research.control_sizer import pick as CP

    pp = FOLDS / f"plan_f15_{label}_{'tr' if seed == 1 else 'pick2'}.json"
    if LABELS[label][3] == "krk":
        _krk_context()
    t, extra = CP.pick("f15", pp, seed)
    extra["threshold"] = t
    for rid in [f"f15_{label}_{seed}"] + ([f"f15_all3k_{seed}"] if label == "cs_aro" else []):
        p = _plan(rid)
        p["thresholds"] = {"f15": t}
        p["threshold_picks"] = {"f15": extra}
        _write(rid, p)
    OUT.mkdir(exist_ok=True)
    (OUT / f"pick_{label}_s{seed}.json").write_text(json.dumps(extra, indent=1) + "\n")
    print(label, seed, json.dumps(extra))
    return 0


# ---------------------------------------------------------------------------------------------------------- keys
def _key(rid: str, seed: int) -> str:
    import run_folds as rf
    from research.control_sizer.pick import _snapshot
    from research.model_check.adapters.nnnc import NNNCAdapter

    p = _plan(rid)
    f = p["folds"][0]
    if seed != 1 and not f["strategy_class"].endswith("_s2"):
        f = dict(f, strategy_class=f"{f['strategy_class']}_s{seed}", model_dir=f"{f['model_dir']}_s{seed}")
    if not (NNNC / f"{f['strategy_class']}.py").is_file():
        rf.generate_fold(f, p["base_strategy"], p["family"], _snapshot(p), seed=seed)
    return NNNCAdapter().model_key(p, f)


def expected_key(book: str) -> str:
    rid, seed = BOOKS[book]
    lab = "cs_aro" if book.startswith(("all3k", "w_free", "cs_aro")) else "g02" if book.startswith("g02") else "g03"
    return _key(f"f15_{lab}_tr" if seed == 1 else f"f15_{lab}_pick2", seed)


def keys() -> int:
    out = {b: {"key": _key(*BOOKS[b]), "expected": expected_key(b)} for b in BOOKS}
    bad = [b for b, v in out.items() if v["key"] != v["expected"]]
    same = [l for l in LABELS if _key(f"f15_{l}_tr", 1) == _key(f"f15_{l}_pick2", 2)]
    miss = sorted({v["expected"] for v in out.values()
                   if not (STRAT / "saved_data" / "models" / v["expected"]).is_dir()})
    print("keys differing from expected:", bad or "none", "| seed-2 key == seed-1:", same or "none", "| missing:", miss or "none")
    OUT.mkdir(exist_ok=True)
    (OUT / "keys.json").write_text(json.dumps({"books": out, "bad": bad, "seed2_equals_seed1": same, "missing": miss}, indent=1) + "\n")
    return 1 if bad or same or miss else 0


# ----------------------------------------------------------------------------------------------------- read-outs
def trades(book: str) -> pd.DataFrame:
    from evaluation.pool import pool

    rid, seed = BOOKS[book]
    p = _plan(rid)
    if seed != 1:
        for f in p["folds"]:
            f["arm_tag"] = f"{f['arm_tag']}_s{seed}"
    r = pool(p)
    if r["folds_missing"]:
        raise SystemExit(f"REFUSED: {book} missing {r['folds_missing']}")
    t = pd.DataFrame(r["trades"])
    t["agree"] = t.enter_tag.astype(str).str.endswith(":agree")
    t.attrs["return_pct"] = float(sum(f["return_pct"] or 0.0 for f in r["per_fold"]))
    return t


def share(seed: int) -> int:
    t = trades(f"g03_s{seed}")
    p = NNNC / "NNNC_CS_ARO_KN_G03_F15_PL_SHARE.py"
    cur = {}
    if p.is_file():
        ns: dict = {}
        exec(p.read_text(), ns)
        cur = ns["AGREE_SHARE_REALISED"]
    cur[seed] = {"f15": round(float(t.agree.mean()), 4)}
    from pprint import pformat

    p.write_text('"""Realised agree share of the g03 f15 book per model seed (research/forward_f15/f15.py share; '
                 'GENERATED)."""\n' f"AGREE_SHARE_REALISED = {pformat(cur)}\n")
    print(seed, cur[seed])
    return 0


def _log_ok(book: str) -> dict:
    rid, seed = BOOKS[book]
    tag = _plan(rid)["folds"][0]["arm_tag"] + ("" if seed == 1 else f"_s{seed}")
    log = Path(f"/tmp/wf_arm_{tag}.log")
    txt = log.read_text(errors="ignore") if log.exists() else ""
    dd = [l for l in txt.splitlines() if "Using data directory:" in l]
    want = "user_data/data/kraken_f15" if book.startswith(("g0", "pl")) else "binanceus"
    return {"log": str(log), "datadir_ok": bool(dd) and all(want in l for l in dd),
            "model_ok": f"saved_data/models/{expected_key(book)}/" in txt}


def check() -> int:
    out = {"books": {}}
    cache = {b: trades(b) for b in BOOKS}
    key = lambda t: set(zip(t.pair, t.open_date.astype(str)))
    end = pd.Timestamp(F15["test_end"], tz="UTC")
    for b, t in cache.items():
        od = pd.to_datetime(t.open_date, utc=True)
        r = {"trades": int(len(t)), **_log_ok(b),
             "in_window": bool(len(t) and od.min() >= pd.Timestamp(F15["test_start"], tz="UTC") and od.max() < end)}
        if b.startswith("pl"):
            g = cache[f"g03_{b[-2:]}"]
            r["entry_overlap"] = round(len(key(t) & key(g)) / max(1, len(key(g))), 4)
        r["pass"] = bool(r["trades"] > 0 and r["datadir_ok"] and r["model_ok"] and r["in_window"]
                         and r.get("entry_overlap", 1.0) >= 0.9)
        out["books"][b] = r
        print(b, json.dumps(r))
    sm = {}
    for s in (1, 2):
        a = float(cache[f"g03_s{s}"].agree.mean())
        pm = float(np.mean([cache[f"pl{k[2:]}_s{s}"].agree.mean() for k in PL]))
        sm[f"s{s}"] = {"arm_agree": round(a, 4), "placebo_mean_agree": round(pm, 4), "ratio": round(pm / a, 3) if a else None}
    out["share_match"] = sm
    picks = {f"{l}_s{s}": json.loads((OUT / f"pick_{l}_s{s}.json").read_text())["achieved_share"] for l in LABELS for s in (1, 2)}
    out["picks_achieved"] = picks
    kj = json.loads((OUT / "keys.json").read_text())
    data = json.loads((OUT / "data_manifest.json").read_text())
    out["data_last_bar_ok"] = all(pd.Timestamp(v["last"]) >= end for v in data.values())
    out["pass"] = bool(all(v["pass"] for v in out["books"].values()) and all(0.45 <= x <= 0.55 for x in picks.values())
                       and not kj["bad"] and not kj["seed2_equals_seed1"] and not kj["missing"]
                       and all(v["ratio"] is not None and 0.5 <= v["ratio"] <= 1.5 for v in sm.values())
                       and out["data_last_bar_ok"])
    print("share", json.dumps(sm), "picks", json.dumps(picks), "\ninstrument", "PASS" if out["pass"] else "FAIL")
    (OUT / "instrument.json").write_text(json.dumps(out, indent=1) + "\n")
    return 0 if out["pass"] else 1


def _krk(t: pd.DataFrame) -> dict:
    from research.venue_kraken.tiers import with_tiers

    w = with_tiers(t)
    return {k: round(100 * float(w[f"net_{k}"].sum()) / WALLET / YEARS, 2) for k in ("taker", "maker")}


def _daily(t: pd.DataFrame, col: str) -> pd.Series:
    d = pd.to_datetime(t.close_date, utc=True).dt.floor("D")
    idx = pd.date_range(F15["test_start"], pd.Timestamp(F15["test_end"]) - pd.Timedelta(days=1), freq="D", tz="UTC")
    return t.groupby(d)[col].sum().reindex(idx, fill_value=0.0)


def _boot(diff: pd.Series) -> list:
    rng = np.random.default_rng(1)
    x = diff.to_numpy(float)
    m = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(2000)]
    return [round(float(np.quantile(m, q)) * len(x), 2) for q in (0.025, 0.975)]


def verdict() -> int:
    from research.venue_kraken.tiers import with_tiers

    ins = json.loads((OUT / "instrument.json").read_text())
    if not ins["pass"]:
        print("REFUSED: instrument failed -- INCONCLUSIVE, no P&L read")
        return 1
    T = {b: trades(b) for b in BOOKS}
    krk = {b: _krk(T[b]) for b in BOOKS if b.startswith(("g0", "pl"))}
    bus = {b: {"pp": round(T[b].attrs["return_pct"], 2), "pct_per_year": round(T[b].attrs["return_pct"] / YEARS, 2),
               "trades": int(len(T[b]))} for b in BOOKS if not b.startswith(("g0", "pl"))}
    mean = lambda d, l, k: (d[f"{l}_s1"][k] + d[f"{l}_s2"][k]) / 2
    ranks = {}
    for s in (1, 2):
        arm = krk[f"g03_s{s}"]["taker"]
        pls = sorted(krk[f"pl{k[2:]}_s{s}"]["taker"] for k in PL)
        ranks[f"s{s}"] = {"beats": int(sum(arm > x for x in pls)), "arm": arm, "placebos_sorted": pls}
    g03_a = mean(krk, "g03", "taker") > mean(krk, "g02", "taker")
    g03_b = all(ranks[s]["beats"] >= 6 for s in ("s1", "s2"))
    cs = mean(bus, "cs_aro", "pp") > bus["w_free"]["pp"]
    a3 = mean(bus, "all3k", "pp") > mean(bus, "cs_aro", "pp")
    kd = lambda b: _daily(with_tiers(T[b]), "net_taker")
    bd = lambda b: _daily(T[b], "profit_abs")
    ci = {"g03_minus_g02_usd_taker": _boot((kd("g03_s1") + kd("g03_s2") - kd("g02_s1") - kd("g02_s2")) / 2),
          "cs_aro_minus_w_free_usd": _boot((bd("cs_aro_s1") + bd("cs_aro_s2")) / 2 - bd("w_free")),
          "all3k_minus_cs_aro_usd": _boot((bd("all3k_s1") + bd("all3k_s2") - bd("cs_aro_s1") - bd("cs_aro_s2")) / 2)}
    doc = {"candidates": {
        "g03": {"verdict": "PASS" if g03_a and g03_b else "FAIL", "beats_g02_seed_mean": g03_a, "placebo_rule": g03_b,
                "g03_taker_seed_mean": round(mean(krk, "g03", "taker"), 2), "g02_taker_seed_mean": round(mean(krk, "g02", "taker"), 2)},
        "cs_aro": {"verdict": "PASS" if cs else "FAIL", "cs_aro_pp_seed_mean": round(mean(bus, "cs_aro", "pp"), 2),
                   "w_free_pp": bus["w_free"]["pp"]},
        "all3k": {"verdict": "PASS" if a3 else "FAIL", "all3k_pp_seed_mean": round(mean(bus, "all3k", "pp"), 2),
                  "cs_aro_pp_seed_mean": round(mean(bus, "cs_aro", "pp"), 2)}},
        "placebo_ranks": ranks, "kraken_pct_per_year": krk, "binanceus": bus,
        "binanceus_cs_aro_at_kraken_tiers_pct_per_year": {s: _krk(T[f"cs_aro_{s}"]) for s in ("s1", "s2")},
        "daily_difference_bootstrap_95ci_total_usd (descriptive)": ci,
        "basis": "Kraken: taker %/yr at a fixed 10,000 USD wallet with Kraken fee tiers from the fold's own volume; "
                 "binance.us: the harness's fold return_pct (pp) and pp / (90/365.25) as %/yr; one 90-day fold"}
    (OUT / "verdict.json").write_text(json.dumps(doc, indent=1) + "\n")
    print(json.dumps({k: v for k, v in doc.items() if k not in ("kraken_pct_per_year",)}, indent=1))
    return 0


if __name__ == "__main__":
    c = sys.argv[1]
    if c == "pick":
        raise SystemExit(pick(sys.argv[2], int(sys.argv[3])))
    if c == "share":
        raise SystemExit(share(int(sys.argv[2])))
    raise SystemExit({"data": data, "build": build, "keys": keys, "check": check, "verdict": verdict}[c]())
