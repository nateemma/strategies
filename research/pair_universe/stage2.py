"""070 stage 2 (preregistration.json + amendment 1): per-fold pair selection by trailing isolated sandbox net5, then
SELECTED vs CURRENT vs 10 random universes on each fold's test window. See STAGE2.md.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.pair_universe.stage2 book
    ... stage2 reproduce                       the instrument gate (existing tables of the current 10; no inference)
    ... stage2 tables --run pu1 --fold f00     INFERENCE: one fold per process, never while research.flh runs
    ... stage2 select --run pu1
    ... stage2 compare --run pu1
    ... stage2 verdict

Exit codes: 0 done, 2 refused, 3 (tables --next) more folds remain.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
STRAT = HERE.parents[1]
BOOK = "w_free_b150w"
BOOK_FILE = HERE / f"book_{BOOK}.json"
REPRO = HERE / "stage2_reproduction.json"
SELECTION = HERE / "stage2_selection.json"
COMPARE = HERE / "stage2_compare.json"
VERDICT = HERE / "stage2_verdict.json"
TABLES_MANIFEST = HERE / "stage2_tables.json"
STAGE1 = HERE / "stage1.json"
DATA = STRAT.parents[1] / "user_data" / "data" / "rules_sandbox" / "pair_universe"
#: the snapshot spec, as research/rules_sandbox/snapshot.BOOKS declares w_aro: ARO tables (same weights: the
#: record's model key is NNNC_ARO_fNN's), model-free width entries, cuts from the plan's base class
SPEC = dict(source="ARO", seed=1, entry="width", base="NNNC_W_FREE")
EARLY = [f"f{i:02d}" for i in range(0, 8)]
LATE = [f"f{i:02d}" for i in range(8, 15)]
TRAIL_DAYS = 365
MIN_TRADES = 15
TOP_K = 10
SEEDS = tuple(range(701, 711))
SLIP_BP = 5.0                      # net5: 2 x 5 bp of stake per trade, on top of the replay's fees
GPU_JOB = "research.flh"
CHUNK = 5                          # pairs per inference pass in `tables`


class Refused(RuntimeError):
    pass


# ------------------------------------------------------------------------------------------------ pure rules

def net5(trades) -> float:
    """Sum of profit_abs net of 2 x 5 bp of stake per trade (research/entry_q90 convention)."""
    return float(sum(t.profit_abs - t.stake * 2 * SLIP_BP / 1e4 for t in trades))


def rank(scores: dict, k: int = TOP_K, min_trades: int = MIN_TRADES) -> tuple[list, list]:
    """scores: pair -> {"trades": n, "net5": x}. (selected, unranked): pairs with < min_trades are not ranked; the k
    highest net5 are selected, ties broken by pair name. Fewer than k rankable -> all of them (flagged by the caller)."""
    ranked = sorted((p for p, s in scores.items() if s["trades"] >= min_trades), key=lambda p: (-scores[p]["net5"], p))
    return ranked[:k], sorted(p for p, s in scores.items() if s["trades"] < min_trades)


def random_universes(eligible, seeds=SEEDS, k: int = TOP_K) -> dict:
    """seed -> k pairs drawn without replacement from the sorted eligible set (numpy default_rng(seed))."""
    pool = sorted(eligible)
    return {int(s): sorted(np.random.default_rng(int(s)).choice(pool, size=k, replace=False).tolist()) for s in seeds}


def both_halves(per_fold: dict, early=EARLY, late=LATE) -> dict:
    """per_fold: fold -> {"selected": net5, "current": net5, "random": [net5 per seed]}. Pass iff in each half
    SELECTED > CURRENT and SELECTED > the random-universe mean (mean over seeds of the half's summed net5)."""
    out, ok = {}, True
    for name, folds in (("early", early), ("late", late)):
        missing = [f for f in folds if f not in per_fold]
        if missing:
            raise Refused(f"{name} half lacks folds {missing}")
        sel = sum(per_fold[f]["selected"] for f in folds)
        cur = sum(per_fold[f]["current"] for f in folds)
        n = {len(per_fold[f]["random"]) for f in folds}
        if len(n) != 1:
            raise Refused(f"{name}: folds hold different numbers of random universes {n}")
        rnd = [sum(per_fold[f]["random"][i] for f in folds) for i in range(n.pop())]
        h = {"selected": round(sel, 2), "current": round(cur, 2), "random": [round(x, 2) for x in rnd],
             "random_mean": round(float(np.mean(rnd)), 2), "beats_current": sel > cur, "beats_random_mean": sel > float(np.mean(rnd)),
             "random_rank_of_selected": 1 + sum(x >= sel for x in rnd)}
        h["pass"] = h["beats_current"] and h["beats_random_mean"]
        ok &= h["pass"]
        out[name] = h
    return {"halves": out, "verdict": "PASS" if ok else "FAIL"}


def require_reproduction(path: Path | None = None) -> dict:
    path = REPRO if path is None else path
    if not Path(path).is_file():
        raise Refused(f"no {Path(path).name}: run `stage2 reproduce` first (the instrument gate)")
    rep = json.loads(Path(path).read_text())
    if rep.get("status") != "PASS":
        raise Refused(f"instrument gate is {rep.get('status')!r}, not PASS: the screen stops (INSTRUMENT_FAILED)")
    return rep


def require_files(paths) -> None:
    missing = [str(p) for p in paths if not Path(p).is_file()]
    if missing:
        raise Refused(f"{len(missing)} needed file(s) missing, e.g. {missing[:3]}; never substituted")


def gpu_job_running() -> bool:
    r = subprocess.run(["pgrep", "-f", GPU_JOB], capture_output=True, text=True)
    return bool(r.stdout.strip())


def trail_window(test_start: str) -> tuple[pd.Timestamp, pd.Timestamp]:
    a = pd.Timestamp(test_start, tz="UTC")
    return a - pd.Timedelta(days=TRAIL_DAYS), a


# ------------------------------------------------------------------------------------------------ book + gate

def book_cmd() -> int:
    from research.rules_sandbox import snapshot as S

    snap = S.build(BOOK, SPEC)
    BOOK_FILE.write_text(json.dumps(snap, indent=1, sort_keys=True, default=str) + "\n")
    print(BOOK, "folds", len(snap["folds"]), "execution", snap["execution"], "add", snap["held_add"], flush=True)
    return 0


def load_book() -> dict:
    if not BOOK_FILE.is_file():
        raise Refused(f"no {BOOK_FILE.name}: run `stage2 book`")
    b = json.loads(BOOK_FILE.read_text())
    for k in ("sizer", "tr", "rule", "gate"):
        if b.get(k):
            raise Refused(f"{BOOK}: {k} is set; stage 2 assumes the plain width book")
    return b


def reproduce_cmd() -> int:
    from research.rules_sandbox import books as B
    from research.rules_sandbox import cache as C
    from research.rules_sandbox import manifest as M
    from research.rules_sandbox import verify as V

    V.frozen_check()
    tol = json.loads(V.PREREG.read_text())["tolerances"]
    book = load_book()
    keys = {}
    man = M.load()
    for f, cfg in book["folds"].items():
        e = man.get(M.table_id(C.path_for(book["source"], f, book["seed"])), {})
        keys[f] = {"book": cfg["model_key"], "table": e.get("model_key"), "same": e.get("model_key") == cfg["model_key"]}
    B._BOOKS[BOOK] = book                       # serve this snapshot through the sandbox's own loader
    per = V.compare_book(BOOK)
    lvl = V.level(per, tol)
    halves = {h: V.gain_test(sum(per[f]["wallet_replay"] for f in fs), sum(per[f]["wallet_real"] for f in fs), tol)
              for h, fs in (("early", EARLY), ("late", LATE))}
    ok = lvl["match_ok"] and lvl["wallet_ok"] and all(t["pass"] for t in halves.values()) and all(k["same"] for k in keys.values())
    rep = {"book": BOOK, "status": "PASS" if ok else "INSTRUMENT_FAILED", "tolerances": tol,
           "gain_test_note": "a single book: each half's summed fold wallet % (replay vs freqtrade) is the 'gain', control = 0",
           "level": lvl, "halves": halves, "model_keys": keys, "causes": V.causes_of(per), "per_fold": per}
    REPRO.write_text(json.dumps(rep, indent=1, default=str) + "\n")
    print(json.dumps({"status": rep["status"], "match": round(lvl["match"], 4), "wallet_diff_max": round(lvl["wallet_diff_max"], 3),
                      **{h: (round(t["replay"], 2), round(t["real"], 2)) for h, t in halves.items()}}), flush=True)
    return 0


# ------------------------------------------------------------------------------------------------ replay

def _load_bars_npz(f: Path) -> tuple:
    from research.exit_coupling import paths as P

    z = np.load(f)
    b = P.Bars(open=z["open"], high=z["high"], low=z["low"], close=z["close"], atr=z["atr"], rvol=z["rvol"], gm=z["gm"])
    return b, z["volume"], z["dates"].astype("datetime64[ns]"), (z["tick"] if "tick" in z.files else None)


@contextlib.contextmanager
def _served(table: pd.DataFrame, bars_dir: Path):
    """Point the sandbox's cache readers at this table and these bars, then restore them: books.replay_fold itself
    (the code the instrument gate verified) does the replay."""
    from research.rules_sandbox import cache as C

    memo: dict = {}

    def bars(p):
        if p not in memo:
            f = bars_dir / f"{p.replace('/', '_')}.npz"
            if not f.is_file():
                raise Refused(f"{p}: no bars at {f}; run `stage2 tables`")
            memo[p] = _load_bars_npz(f)
        return memo[p]

    saved = (C.load_table, C.load_bars, C.load_ticks)
    C.load_table = lambda *a, **k: table.copy()
    C.load_bars = lambda p: bars(p)[:3]
    C.load_ticks = lambda p: bars(p)[3]
    try:
        yield
    finally:
        C.load_table, C.load_bars, C.load_ticks = saved


def replay(book: dict, fold: str, table: pd.DataFrame, pairs, start, end, bars_dir: Path):
    """One sandbox replay of `pairs` (whitelist order as given) over [start, end) with the fold's rules and wallet."""
    from research.rules_sandbox import books as B

    view = copy.deepcopy(book)
    view["whitelist"] = list(pairs)
    view["entry_score"] = None              # no score rule: the startup table is never read
    view["folds"][fold]["test_start"] = str(pd.Timestamp(start).date())
    view["folds"][fold]["test_end"] = str(pd.Timestamp(end).date())
    t = table[table["pair"].isin(pairs)]
    with _served(t, bars_dir):
        res, _ = B.replay_fold(view, fold, add_book_rule=False)
    return res


# ------------------------------------------------------------------------------------------------ tables (inference)

def run_dir(run: str) -> Path:
    return DATA / run


def table_path(run: str, fold: str, window: str) -> Path:
    return run_dir(run) / f"{fold}_{window}.parquet"


def stage1_fold(fold: str) -> dict:
    return json.loads(STAGE1.read_text())["folds"][fold]


def pairs_for(book: dict, fold: str, window: str) -> list:
    """trail: the fold's 20 eligible; test: eligible and the current 10 (CURRENT replays on the same pipeline)."""
    el = [f"{s}/USDT" for s in stage1_fold(fold)["eligible"]]
    return sorted(el) if window == "trail" else sorted(set(el) | set(book["whitelist"]))


def _fold_table(cls: str, timerange: str, pairs: list) -> pd.DataFrame:
    """research/nnnc_framework/signals.fold_table with the data pairs replaced. The strategy keeps config_wf.json's
    whitelist, so its model key (which reads the config whitelist) resolves to the arm's own weights."""
    import research.nnnc_framework.signals as SG  # sets FT_MODEL_EVAL_STRICT=1
    from freqtrade.data import history

    real = history.load_data

    def load_data(**kw):
        return real(**(kw | {"pairs": list(pairs)}))

    history.load_data = load_data
    try:
        return SG.fold_table(cls, timerange, "NNNC")
    finally:
        history.load_data = real


def _build_bars(pairs: list, bars_dir: Path) -> None:
    """research/rules_sandbox/cache.build_bars for these pairs, into this run's own directory; existing files kept."""
    from research.clfstudy.data import load_pair
    from research.exit_coupling import feasibility as F
    from research.rules_sandbox import cache as C

    bars_dir.mkdir(parents=True, exist_ok=True)
    for p in pairs:
        f = bars_dir / f"{p.replace('/', '_')}.npz"
        if f.is_file():
            continue
        b, dates = F.bars_for(p)
        df = load_pair(p)
        np.savez(f, open=b.open, high=b.high, low=b.low, close=b.close, atr=b.atr, rvol=b.rvol, gm=b.gm,
                 volume=df["volume"].to_numpy(float), tick=C._ticks(df), dates=dates.tz_localize(None).to_numpy("datetime64[ns]"))
        F._BARS.pop(p, None)
        print("bars", p, len(dates), flush=True)


def with_bars(pairs: list, bars_dir: Path, start, end) -> list:
    """The pairs with at least one 15m bar in [start, end). A pair with none (XRP/USDT: off binance.us 2021-01-13 ..
    2023-07-14, so f00/f01) cannot appear in a signal table; the book's own run held it in the whitelist untraded."""
    a, b = pd.Timestamp(start).tz_localize(None), pd.Timestamp(end).tz_localize(None)
    out = []
    for p in pairs:
        d = np.load(bars_dir / f"{p.replace('/', '_')}.npz")["dates"]
        if ((d >= np.datetime64(a)) & (d < np.datetime64(b))).any():
            out.append(p)
    return out


def tables_cmd(run: str, fold: str | None, nxt: bool) -> int:
    from research.rules_sandbox import cache as C
    from research.rules_sandbox import manifest as M

    if gpu_job_running():
        raise Refused(f"a {GPU_JOB} process is running (pgrep -f {GPU_JOB}): one heavy job at a time")
    book = load_book()
    folds = sorted(book["folds"])
    todo = [f for f in folds if not all(table_path(run, f, w).is_file() for w in ("trail", "test"))]
    if fold is None:
        if not nxt:
            raise Refused("name --fold fNN or pass --next: one fold per process")
        if not todo:
            print("all folds tabled", flush=True)
            return 0
        fold = todo[0]
    cfg = book["folds"][fold]
    key = C.model_key_of(cfg["class"])
    if key != cfg["model_key"]:
        raise Refused(f"{cfg['class']}: model key {key} differs from the recorded arm's {cfg['model_key']}")
    man = json.loads(TABLES_MANIFEST.read_text()) if TABLES_MANIFEST.is_file() else {}
    a = pd.Timestamp(cfg["test_start"], tz="UTC")
    windows = {"trail": trail_window(cfg["test_start"]), "test": (a, pd.Timestamp(cfg["test_end"], tz="UTC"))}
    _build_bars(sorted(set(pairs_for(book, fold, "test"))), run_dir(run) / "bars")
    for w, (s, e) in windows.items():
        dest = table_path(run, fold, w)
        if dest.is_file():
            continue                        # never overwritten; a rebuild takes a new run id
        pairs = pairs_for(book, fold, w)
        tr = f"{s:%Y%m%d}-{e:%Y%m%d}"
        # CHUNK pairs per pass bounds memory; values do not depend on the batch (no cross-pair input: no regime
        # gate, aggregate_pairs off in _load_fold_context)
        t = pd.concat([_fold_table(cfg["class"], tr, pairs[i:i + CHUNK]) for i in range(0, len(pairs), CHUNK)], ignore_index=True)
        t["date"] = pd.to_datetime(t["date"], utc=True)
        got = sorted(t["pair"].unique())
        want = with_bars(pairs, run_dir(run) / "bars", s, e)   # amendment 3: pairs with no candles in the window
        if got != want:
            raise Refused(f"{fold} {w}: table holds {got}, expected {want}: not written")
        dest.parent.mkdir(parents=True, exist_ok=True)
        t.to_parquet(dest)
        man[f"{run}/{dest.name}"] = {"run": run, "fold": fold, "window": w, "timerange": tr, "class": cfg["class"],
                                     "model_key": key, "pairs": want, "no_bars": sorted(set(pairs) - set(want)),
                                     "rows": int(len(t)), "content_hash": M.content_hash(t)}
        TABLES_MANIFEST.write_text(json.dumps(dict(sorted(man.items())), indent=1) + "\n")
        print(run, fold, w, tr, len(pairs), "pairs", len(t), "rows", flush=True)
    return 3 if nxt and len(todo) > 1 else 0


def load_run_table(run: str, book: dict, fold: str, window: str) -> pd.DataFrame:
    from research.rules_sandbox import cache as C
    from research.rules_sandbox import manifest as M

    p = table_path(run, fold, window)
    entry = (json.loads(TABLES_MANIFEST.read_text()) if TABLES_MANIFEST.is_file() else {}).get(f"{run}/{p.name}")
    if not p.is_file() or entry is None:
        raise Refused(f"{run} {fold} {window}: no table (or no manifest entry) at {p}; run `stage2 tables`")
    t = pd.read_parquet(p)
    if M.content_hash(t) != entry["content_hash"]:
        raise Refused(f"{p}: content differs from its manifest entry")
    if entry["model_key"] != book["folds"][fold]["model_key"]:
        raise Refused(f"{p}: model key {entry['model_key']} is not the arm's {book['folds'][fold]['model_key']}")
    t["date"] = pd.to_datetime(t["date"], utc=True)
    if (t["date"] > C.LAST_TEST_END).any():
        raise Refused(f"{p}: holds bars after {C.LAST_TEST_END:%Y-%m-%d}, the forward window")
    return t


def _need_tables(run: str, book: dict, windows) -> None:
    require_files([table_path(run, f, w) for f in sorted(book["folds"]) for w in windows])
    require_files([run_dir(run) / "bars" / f"{p.replace('/', '_')}.npz" for f in sorted(book["folds"])
                   for p in pairs_for(book, f, "test")])


# ------------------------------------------------------------------------------------------------ select / compare / verdict

def select_cmd(run: str) -> int:
    require_reproduction()
    book = load_book()
    _need_tables(run, book, ("trail",))
    doc = {"book": BOOK, "run": run, "rule": {"trail_days": TRAIL_DAYS, "min_trades": MIN_TRADES, "top_k": TOP_K,
                                               "slippage_bp_per_side": SLIP_BP, "ties": "pair name"}, "folds": {}}
    for f in sorted(book["folds"]):
        t = load_run_table(run, book, f, "trail")
        s, e = trail_window(book["folds"][f]["test_start"])
        scores = {}
        for p in pairs_for(book, f, "trail"):
            res = replay(book, f, t, [p], s, e, run_dir(run) / "bars")   # isolated: the pair alone, same wallet
            scores[p] = {"trades": len(res.trades), "net5": round(net5(res.trades), 4)}
        sel, unranked = rank(scores)
        doc["folds"][f] = {"window": [str(s), str(e)], "scores": scores, "selected": sel, "unranked": unranked,
                           "short": len(sel) < TOP_K, "overlap_with_current": sorted(set(sel) & set(book["whitelist"]))}
        print(f, "selected", [p.split("/")[0] for p in sel], "overlap", len(doc["folds"][f]["overlap_with_current"]), flush=True)
    SELECTION.write_text(json.dumps(doc, indent=1) + "\n")
    return 0


def _universe(res) -> dict:
    by: dict = {}
    for tr in res.trades:
        by.setdefault(tr.pair, []).append(tr)
    return {"trades": len(res.trades), "net5": round(net5(res.trades), 4), "wallet_profit_pct": res.wallet_profit_pct,
            "per_pair": {p: {"trades": len(v), "net5": round(net5(v), 4)} for p, v in sorted(by.items())}}


def compare_cmd(run: str) -> int:
    from research.rules_sandbox import records as RC

    rep = require_reproduction()
    book = load_book()
    require_files([SELECTION])
    sel = json.loads(SELECTION.read_text())
    if sel.get("run") != run:
        raise Refused(f"{SELECTION.name} was made from run {sel.get('run')!r}, not {run!r}")
    _need_tables(run, book, ("test",))
    doc = {"book": BOOK, "run": run, "seeds": list(SEEDS), "folds": {}}
    for f in sorted(book["folds"]):
        cfg = book["folds"][f]
        t = load_run_table(run, book, f, "test")
        s, e = cfg["test_start"], cfg["test_end"]
        el = [f"{x}/USDT" for x in stage1_fold(f)["eligible"]]
        go = lambda pairs: replay(book, f, t, pairs, s, e, run_dir(run) / "bars")  # noqa: E731
        cur = go(book["whitelist"])
        out = {"selected_pairs": sel["folds"][f]["selected"], "current": _universe(cur),
               "selected": _universe(go(sel["folds"][f]["selected"])),
               "current_trades_hash": RC.trades_hash(cur.trades),
               "current_wallet_vs_reproduction_pp": (cur.wallet_profit_pct or 0.0) - rep["per_fold"][f]["wallet_replay"],
               "random": {}}
        for seed, pairs in random_universes(el).items():
            out["random"][str(seed)] = {"pairs": pairs, **_universe(go(pairs))}
        doc["folds"][f] = out
        print(f, "selected", out["selected"]["net5"], "current", out["current"]["net5"],
              "random mean", round(float(np.mean([r["net5"] for r in out["random"].values()])), 2), flush=True)
    COMPARE.write_text(json.dumps(doc, indent=1, default=str) + "\n")
    return 0


def verdict_cmd() -> int:
    require_reproduction()
    book = load_book()
    require_files([COMPARE])
    cmp_ = json.loads(COMPARE.read_text())
    missing = [f for f in sorted(book["folds"]) if f not in cmp_["folds"]]
    if missing:
        raise Refused(f"{COMPARE.name} lacks folds {missing}")
    per = {f: {"selected": v["selected"]["net5"], "current": v["current"]["net5"],
               "random": [v["random"][str(s)]["net5"] for s in SEEDS]} for f, v in cmp_["folds"].items()}
    res = both_halves(per)
    doc = {"book": BOOK, "run": cmp_["run"], **res, "per_fold": per,
           "rule": "PASS iff in BOTH halves (early f00..f07, late f08..f14) SELECTED net5 > CURRENT net5 AND > the random-universe mean",
           "on_pass": "earns ONE pre-registered freqtrade arm (w_free_b150w on the per-fold selected pairlist); nothing adopted",
           "cost_caveat": "no validated pair-agnostic cost model (053); new pairs' real spreads are unmeasured"}
    VERDICT.write_text(json.dumps(doc, indent=1) + "\n")
    print(json.dumps({"verdict": res["verdict"], **{h: {k: v[k] for k in ("selected", "current", "random_mean", "pass")}
                                                    for h, v in res["halves"].items()}}), flush=True)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["book", "reproduce", "tables", "select", "compare", "verdict"])
    ap.add_argument("--run", default="pu1")
    ap.add_argument("--fold")
    ap.add_argument("--next", action="store_true")
    a = ap.parse_args(argv)
    try:
        if a.cmd == "book":
            return book_cmd()
        if a.cmd == "reproduce":
            return reproduce_cmd()
        if a.cmd == "tables":
            return tables_cmd(a.run, a.fold, a.next)
        if a.cmd == "select":
            return select_cmd(a.run)
        if a.cmd == "compare":
            return compare_cmd(a.run)
        return verdict_cmd()
    except Refused as e:
        print("REFUSED:", e, flush=True)
        return 2


if __name__ == "__main__":
    sys.path[:0] = [str(STRAT), str(STRAT / "evaluation")]
    sys.exit(main())
