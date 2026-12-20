"""088 live path for the candle-only rule (research/exit_pot/preregistration_shadow.json; f16 amendment 9).

    parity  A: the live feature code at a minute boundary vs the backtest's features on every 088 decision (rule);
            B: the same decisions with the decision instant moved inside the next minute (reported)
    shadow  C: score the Kraken dry-run bot's custom exits (DB copy, read-only) with the frozen rule; prints BEFORE each
            exit only -- no outcome is fetched or computed before the f16 verdict

    PYTHONPATH=.:evaluation:NNNC ../../.venv/bin/python -m research.exit_pot.shadow parity|shadow
"""
from __future__ import annotations

import hashlib
import json
import math
import sqlite3
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from research.exit_pot import candle as C
from research.exit_pot import pot as P

ROOT = P.STRAT.parents[1]
DB = ROOT / "tradesv3.kraken_dryrun.sqlite"
CUSTOM = {"take_profit"} | P.TIME_REASONS
MODEL_SHA = "c763ac291dd6518f985932801bb59f50ea800a7730b6047cb85a27c6f273653e"
LOOKBACK = 360                                        # seconds of prints before the decision


def live_candle(w: pd.DataFrame, tau: float) -> list[float]:
    """c_ret_1, c_range_1, c_ret_5 from prints with ts < tau only (preregistration_shadow.json live_features)"""
    w = w[w.ts < tau]
    m = w[w.ts >= tau - 60]
    r1 = float(m.price.iloc[-1] / m.price.iloc[0] - 1) if len(m) else 0.0
    rg = float(m.price.max() / m.price.min() - 1) if len(m) else 0.0
    b5 = w[w.ts < tau - 300]
    r5 = float(w.price.iloc[-1] / b5.price.iloc[-1] - 1) if len(w) and len(b5) else 0.0
    return [r1, rg, r5]


def _model() -> dict:
    sha = hashlib.sha256(C.MODEL.read_bytes()).hexdigest()
    if sha != MODEL_SHA:
        raise SystemExit(f"REFUSED: model hash changed ({sha})")
    return json.loads(C.MODEL.read_text())


def parity() -> int:
    m = _model()
    d = P._dec().merge(pd.read_csv(P.OUT / "features.csv"), on="id")
    rows = []
    for r in d.itertuples():
        w = P._win(r.sym, r.wid)
        if w is None:
            continue
        tau = r.time.timestamp() + 60
        rest = [r.dist_bp, r.is_tp, r.is_time]
        bt = [r.c_ret_1, r.c_range_1, r.c_ret_5]
        lv = live_candle(w, tau)
        tb, pb, _ = C.take(m, bt + rest)
        tl, pl, _ = C.take(m, lv + rest)
        u = int(hashlib.sha256(f"088shadow|{r.id}".encode()).hexdigest(), 16) / 2 ** 256
        tau2 = tau + 60 * u
        w2 = w[w.ts < tau2]
        price = float(w2.price.iloc[-1]) if len(w2) else r.close
        post = math.ceil(price / r.tick - 1e-9) * r.tick + r.tick
        tm, _, _ = C.take(m, live_candle(w, tau2) + [1e4 * (post - price) / price, r.is_tp, r.is_time])
        rows.append({"id": r.id, "period": r.period, "era": r.era, "seed": r.seed, "take_bt": tb, "take_live": tl,
                     "feat_ok": bool(np.allclose(lv, bt, rtol=0, atol=1e-9)), "p_diff": abs(pb - pl), "take_mid": tm})
    t = pd.DataFrame(rows)

    def agg(x: pd.DataFrame) -> dict:
        return {"n": int(len(x)), "take_agree": round(float((x.take_bt == x.take_live).mean()), 5),
                "feat_agree": round(float(x.feat_ok.mean()), 5), "max_p_diff": float(x.p_diff.max()),
                "take_share_bt": round(float(x.take_bt.mean()), 4),
                "B_mid_minute_take_agree": round(float((x.take_mid == x.take_bt).mean()), 4),
                "B_mid_minute_take_share": round(float(x.take_mid.mean()), 4)}
    by = {f"{p}_{e}" if p == "wf" else p: agg(g) for (p, e), g in t.groupby(["period", "era"])}
    tot = agg(t)
    ok = all(v["take_agree"] >= 0.99 and v["feat_agree"] >= 0.99 for v in [tot, *by.values()])
    bad = t[(t.take_bt != t.take_live) | ~t.feat_ok].head(10)
    out = {"A_pass": bool(ok), "overall": tot, "by_period": by, "decisions_without_window": int(len(d) - len(t)),
           "examples_disagree": bad.to_dict("records"), "model_sha256": MODEL_SHA,
           "note": "A is the rule (take_agree and feat_agree >= 0.99 overall and per period); B_* are reported only"}
    (P.OUT / "shadow_parity.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
    print(json.dumps({k: out[k] for k in ("A_pass", "overall", "by_period")}, indent=1))
    return 0 if ok else 1


def _bot_exits() -> pd.DataFrame:
    with tempfile.TemporaryDirectory() as td:
        cp = Path(td) / "kdr.sqlite"
        src = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
        dst = sqlite3.connect(cp)
        src.backup(dst)
        src.close()
        q = pd.read_sql("select t.id trade_id, t.pair, t.open_date, t.exit_reason, o.order_date, o.price "
                        "from trades t join orders o on o.ft_trade_id = t.id "
                        "where t.is_open = 0 and o.ft_order_side = 'sell' and o.status = 'closed'", dst)
        dst.close()
    q = q[q.exit_reason.isin(CUSTOM)].copy()
    q["tau"] = pd.to_datetime(q.order_date, utc=True)
    return q.sort_values("tau").drop_duplicates("trade_id", keep="first")


def shadow() -> int:
    import ccxt

    m = _model()
    q = _bot_exits()
    f = P.OUT / "shadow.csv"
    old = pd.read_csv(f) if f.exists() else pd.DataFrame(columns=["trade_id"])
    todo = q[~q.trade_id.isin(old.trade_id)]
    ex = ccxt.kraken({"enableRateLimit": True, "timeout": 30000})
    ex.load_markets()
    rows, bad = [], []
    for r in todo.itertuples():
        tau = r.tau.timestamp()
        mk = ex.market(r.pair)
        w = P._fetch_window(ex, mk["id"], r.tau - pd.Timedelta(seconds=LOOKBACK), r.tau)
        if w is None:
            bad.append(int(r.trade_id))
            continue
        assert (w.ts < tau).all(), "a print at or after the decision was used"
        tk = float(mk["precision"]["price"])
        post = math.ceil(r.price / tk - 1e-9) * tk + tk
        x = live_candle(w, tau) + [1e4 * (post - r.price) / r.price, float(r.exit_reason == "take_profit"),
                                   float(r.exit_reason in P.TIME_REASONS)]
        tk_, p, e = C.take(m, x)
        rows.append({"trade_id": int(r.trade_id), "pair": r.pair, "open_date": r.open_date, "decision": r.tau.isoformat(),
                     "reason": r.exit_reason, "price": r.price, "tick": tk, "post": post,
                     **dict(zip(P.CANDLE, x)), "prints_60s": int((w.ts >= tau - 60).sum()), "p": p, "exp_bp": e,
                     "take": tk_})
    s = pd.concat([old, pd.DataFrame(rows)], ignore_index=True) if rows else old
    s.to_csv(f, index=False)
    out = {"decisions": int(len(s)), "custom_exits_in_db": int(len(q)), "unscored_incomplete_window": bad,
           "take_share": round(float(s["take"].astype(bool).mean()), 3) if len(s) else None,
           "model_sha256": MODEL_SHA, "db_copied_at": pd.Timestamp.now(tz="UTC").isoformat(),
           "instrument_pass": bool(not bad and len(s) == len(q)),
           "note": "no outcome (post fill, later price, saving) is fetched or computed before the f16 verdict (amendment 9)"}
    (P.OUT / "shadow.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))
    print(s.drop(columns=["open_date"]).to_string(index=False))
    return 0 if out["instrument_pass"] else 1


if __name__ == "__main__":
    raise SystemExit({"parity": parity, "shadow": shadow}[sys.argv[1]]())
