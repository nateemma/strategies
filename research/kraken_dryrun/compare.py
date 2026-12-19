"""Kraken dry-run vs backtest, trade by trade (live-readiness item 6; LIVE_READINESS.md). Read-only on the bot.

The bot (scripts/kraken_dryrun.sh, config_kraken_dryrun.json, class NNNC_CS_ARO_KN_G03, mainline model) ran with
  window A  2026-12-08 05:57 UTC (start) .. 2026-12-16 15:40 UTC: width cut 0.0784 (f13's cut)
  window B  2026-12-16 15:40 UTC (restart, commit 1775afd3) .. data end: width cut 0.0944 (the causal cut)
and agree threshold 0.7573 throughout. Each window is backtested with the bot's own config file (unchanged; datadir
passed on the command line, as freqtrade ignores the config's), the bot's class (window A: a subclass with the old
cut), and Kraken bars: the archive (to 2026-09-30) + bars built from Kraken's public trade prints (venue_kraken.forward,
accepted on the archive overlap), empty 15m intervals filled at the previous close with zero volume.

Matching rule (fixed before reading the backtest's trades): same pair, entry within 15 minutes. Reported per pair:
entry price difference (bp), exit time / reason agreement, profit difference; and every unmatched trade both ways.

    PYTHONPATH=.:evaluation:NNNC ../../.venv/bin/python -m research.kraken_dryrun.compare data|data1m|run [--1m]|compare [--1m]
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
STRAT = HERE.parents[1]
ROOT = STRAT.parents[1]
DATA = ROOT / "user_data" / "data"
ARCHIVE = DATA / "kraken_priced"
FWD = DATA / "external" / "kraken" / "fwd15"
DR = DATA / "kraken_dr"
OUT = HERE / "out"
DB = ROOT / "tradesv3.kraken_dryrun.sqlite"
CFG = "user_data/strategies/config/config_kraken_dryrun.json"
SYMS = ("ZEC", "XRP", "SOL", "LINK", "NEAR", "AAVE", "AVAX", "LTC", "BCH", "DOT", "BTC", "ETH")
END = pd.Timestamp("2026-12-19 11:00", tz="UTC")          # bars written up to (excluding) this: all pairs complete
START = pd.Timestamp("2026-12-08 05:57", tz="UTC")
SWITCH = pd.Timestamp("2026-12-16 15:40", tz="UTC")
BASE = "NNNC_CS_ARO_KN_G03"
OLD = f"{BASE}_DRA"
WIN = {"A": (OLD, START, SWITCH), "B": (BASE, SWITCH, END)}


def data() -> int:
    acc = json.loads((STRAT / "research/venue_kraken/forward_check.json").read_text())
    if not all(v["status"] == "ACCEPTED" for v in acc.values()):
        raise SystemExit("REFUSED: forward bars not accepted on the archive overlap")
    DR.mkdir(exist_ok=True)
    man = {}
    for s in SYMS:
        a = pd.read_feather(ARCHIVE / f"{s}_USDT-15m.feather")
        a["date"] = pd.to_datetime(a["date"], utc=True)
        f = pd.read_feather(FWD / f"{s}USD_15.feather")
        f["date"] = pd.to_datetime(f["date"], utc=True)
        f = f[(f.date > a.date.max()) & (f.date < END)].set_index("date")
        present = len(f)
        idx = pd.date_range(a.date.max() + pd.Timedelta(minutes=15), END - pd.Timedelta(minutes=15), freq="15min", tz="UTC")
        f = f.reindex(idx)
        f["close"] = f["close"].ffill().fillna(float(a.close.iloc[-1]))
        for c in ("open", "high", "low"):
            f[c] = f[c].fillna(f["close"])
        f["volume"] = f["volume"].fillna(0.0)
        f = f.rename_axis("date").reset_index()[["date", "open", "high", "low", "close", "volume"]]
        t = pd.concat([a[["date", "open", "high", "low", "close", "volume"]], f], ignore_index=True)
        t["date"] = t["date"].astype(a["date"].dtype)
        if not (t.date.diff().dropna() == pd.Timedelta(minutes=15)).all():
            raise SystemExit(f"REFUSED: {s} bars not continuous")
        p = DR / f"{s}_USD-15m.feather"
        t.to_feather(p)
        man[s] = {"bars": int(len(t)), "forward_bars": int(len(f)), "forward_filled": int(len(f) - present),
                  "last": str(t.date.max()), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
        print(s, json.dumps(man[s]))
    OUT.mkdir(exist_ok=True)
    (OUT / "data_manifest.json").write_text(json.dumps(man, indent=1) + "\n")
    _class_a()
    return 0


def data1m() -> int:
    """1-minute bars from the same trade prints (2026-11-01 .. END) for --timeframe-detail; accepted iff the traded minutes
    rebuild >= 99 % of the traded 15m bars in that span exactly"""
    import numpy as np

    trades = DATA / "external" / "kraken" / "trades"
    a0 = pd.Timestamp("2026-11-01", tz="UTC")
    man = {}
    for s in SYMS:
        t = pd.read_parquet(trades / f"{s}USD.parquet")
        t = t[(t.ts >= a0.value // 10**6) & (t.ts < END.value // 10**6)].sort_values(["ts", "id"])
        t["date"] = pd.to_datetime(t.ts, unit="ms", utc=True).dt.floor("1min")
        g = t.groupby("date")
        m = pd.DataFrame({"open": g.price.first(), "high": g.price.max(), "low": g.price.min(), "close": g.price.last(),
                          "volume": g.amount.sum()})
        r = m.resample("15min").agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna()
        q = pd.read_feather(DR / f"{s}_USD-15m.feather").set_index("date")
        j = q.join(r, rsuffix="_m", how="inner")
        j = j[j.volume > 0]
        ok = np.all([np.isclose(j[c], j[f"{c}_m"], rtol=1e-9) for c in ("open", "high", "low", "close")], axis=0)
        idx = pd.date_range(a0, END - pd.Timedelta(minutes=1), freq="1min", tz="UTC")
        n = len(m)
        m = m.reindex(idx)
        m["close"] = m["close"].ffill().bfill()
        for c in ("open", "high", "low"):
            m[c] = m[c].fillna(m["close"])
        m["volume"] = m["volume"].fillna(0.0)
        m = m.rename_axis("date").reset_index()
        m["date"] = m["date"].astype("datetime64[ms, UTC]")
        p = DR / f"{s}_USD-1m.feather"
        m.to_feather(p)
        man[s] = {"bars_1m": int(len(m)), "traded_minutes": int(n), "rebuild_15m_match": round(float(ok.mean()), 5)}
        print(s, json.dumps(man[s]))
    (OUT / "data_manifest_1m.json").write_text(json.dumps(man, indent=1) + "\n")
    bad = [s for s, v in man.items() if v["rebuild_15m_match"] < 0.99]
    print("1m data accepted" if not bad else f"REFUSED: {bad}")
    return 1 if bad else 0


def _class_a() -> None:
    """the bot's class as it ran before 2026-12-16 (width cut 0.0784 = NNNC_CS_ARO_KN's 20210101-20260614 entry)"""
    nn = STRAT / "NNNC"
    (nn / f"{OLD}.py").write_text(
        "# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301\n# type: ignore\n"
        f'"""{OLD}: {BASE} with the width cut the Kraken dry-run bot used before 2026-12-16 (research/kraken_dryrun/compare.py; GENERATED)."""\n'
        "import sys\nfrom pathlib import Path\n\nsys.path.append(str(Path(__file__).parent))\n\n"
        f"from {BASE} import {BASE}  # noqa: E402\nfrom NNNC_CS_ARO_KN import NNNC_CS_ARO_KN  # noqa: E402\n\n\n"
        f"class {OLD}({BASE}):\n"
        f'    WIDTH_CUTS = {{**{BASE}.WIDTH_CUTS, None: NNNC_CS_ARO_KN.WIDTH_CUTS["20210101-20260614"]}}\n')
    d = json.loads((nn / f"{BASE}.json").read_text())
    d["strategy_name"] = OLD
    (nn / f"{OLD}.json").write_text(json.dumps(d, indent=4) + "\n")


def _bot_trades() -> pd.DataFrame:
    """a copy of the bot's database (with its WAL), so the live file is never opened"""
    with tempfile.TemporaryDirectory() as td:
        for ext in ("", "-wal", "-shm"):
            if Path(f"{DB}{ext}").exists():
                shutil.copy(f"{DB}{ext}", f"{td}/db.sqlite{ext}")
        with sqlite3.connect(f"{td}/db.sqlite") as c:
            t = pd.read_sql("select pair, open_date, close_date, open_rate, close_rate, stake_amount, exit_reason, enter_tag, "
                            "close_profit_abs, is_open from trades", c)
    for k in ("open_date", "close_date"):
        t[k] = pd.to_datetime(t[k], utc=True, format="ISO8601")
    return t


def run(detail: bool = False) -> int:
    env = {**os.environ, "FT_MLX_DEVICE": "cpu", "FT_MODEL_EVAL_STRICT": "1", "PYTHONPATH": "user_data/strategies"}
    OUT.mkdir(exist_ok=True)
    for w, (cls, a, b) in WIN.items():
        tr = f"{int(a.timestamp())}-{int(b.timestamp())}"
        res = OUT / f"bt_{w}{'_1m' if detail else ''}"
        res.mkdir(exist_ok=True)
        cmd = [str(ROOT / ".venv/bin/freqtrade"), "backtesting", "-c", CFG, "--datadir", str(DR.relative_to(ROOT)),
               "--strategy-path", "user_data/strategies/NNNC", "-s", cls, "--timerange", tr, "--cache", "none",
               "--export", "trades", "--backtest-directory", str(res.relative_to(ROOT))] + (["--timeframe-detail", "1m"] if detail else [])
        log = Path(f"/tmp/dr_bt_{w}{'_1m' if detail else ''}.log")
        with log.open("w") as fh:
            rc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=fh, stderr=subprocess.STDOUT).returncode
        txt = log.read_text(errors="ignore")
        model = [l.split("MLX model loaded: ")[1].strip() for l in txt.splitlines() if "MLX model loaded: " in l]
        print(w, cls, tr, "rc", rc, "model", sorted({Path(m).parent.name for m in model}))
        if rc:
            print(txt[-3000:])
            return rc
    return 0


def _bt_trades(w: str, detail: bool = False) -> pd.DataFrame:
    import zipfile

    z = sorted((OUT / f"bt_{w}{'_1m' if detail else ''}").glob("*.zip"))
    if not z:
        raise SystemExit(f"no backtest result for window {w}")
    with zipfile.ZipFile(z[-1]) as zf:
        name = next(n for n in zf.namelist() if n.endswith(".json") and "_config" not in n and "meta" not in n)
        d = json.loads(zf.read(name))
    t = pd.DataFrame(next(iter(d["strategy"].values()))["trades"])
    if t.empty:
        return t
    for k in ("open_date", "close_date"):
        t[k] = pd.to_datetime(t[k], utc=True)
    return t[["pair", "open_date", "close_date", "open_rate", "close_rate", "stake_amount", "exit_reason", "enter_tag", "profit_abs"]]


def compare(detail: bool = False) -> int:
    bot = _bot_trades()
    bt = pd.concat([_bt_trades(w, detail).assign(window=w) for w in WIN], ignore_index=True)
    bot["window"] = ["A" if o < SWITCH else "B" for o in bot.open_date]
    rows, used = [], set()
    for i, r in bot.iterrows():
        c = bt[(bt.pair == r.pair) & ((bt.open_date - r.open_date).abs() <= pd.Timedelta(minutes=15))] if len(bt) else bt
        c = c[~c.index.isin(used)]
        if len(c):
            j = c.index[0]
            used.add(j)
            m = bt.loc[j]
            rows.append({"pair": r.pair, "window": r.window, "open_bot": str(r.open_date), "open_bt": str(m.open_date),
                         "entry_bp": round(1e4 * (r.open_rate / m.open_rate - 1), 1), "tag_same": r.enter_tag == m.enter_tag,
                         "stake_bot": round(float(r.stake_amount), 1), "stake_bt": round(float(m.stake_amount), 1),
                         "exit_bot": r.exit_reason, "exit_bt": m.exit_reason,
                         "close_minutes_diff": round((r.close_date - m.close_date).total_seconds() / 60, 1),
                         "profit_bot": round(float(r.close_profit_abs), 2), "profit_bt": round(float(m.profit_abs), 2)})
        else:
            rows.append({"pair": r.pair, "window": r.window, "open_bot": str(r.open_date), "open_bt": None, "exit_bot": r.exit_reason,
                         "profit_bot": round(float(r.close_profit_abs), 2)})
    extra = bt[~bt.index.isin(used)] if len(bt) else bt
    m = [x for x in rows if x.get("open_bt")]
    res = {"detail": "1m" if detail else "15m", "rule": "same pair, entry within 15 minutes", "data_end": str(END), "windows": {w: [str(a), str(b), c] for w, (c, a, b) in WIN.items()},
           "bot_trades": int(len(bot)), "backtest_trades": int(len(bt)), "matched": len(m),
           "bot_only": [x for x in rows if not x.get("open_bt")],
           "backtest_only": [{"pair": x.pair, "window": x.window, "open": str(x.open_date), "exit": x.exit_reason,
                              "profit": round(float(x.profit_abs), 2)} for x in extra.itertuples()],
           "matched_trades": m,
           "same_exit_reason": sum(1 for x in m if x["exit_bot"] == x["exit_bt"]),
           "profit_bot_total": round(float(bot.close_profit_abs.sum()), 2),
           "profit_bt_total": round(float(bt.profit_abs.sum()), 2) if len(bt) else 0.0}
    (OUT / f"compare{'_1m' if detail else ''}.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k != "matched_trades"}, indent=1))
    for x in m:
        print(x)
    return 0


if __name__ == "__main__":
    d1 = "--1m" in sys.argv
    raise SystemExit({"data": data, "data1m": data1m, "run": lambda: run(d1), "compare": lambda: compare(d1)}[sys.argv[1]]())
