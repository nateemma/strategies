"""119 coin lists for 2020-2021, by 109's rule (volumes and listing dates only, no trade result)

    PYTHONPATH=.:evaluation:NNNC:utils ../../.venv/bin/python -m research.short_old_years.lists
"""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from research.rv_unseen import rv
from research.short_side import ss

HERE = Path(__file__).resolve().parent
UNI, META = HERE / "universe.json", HERE / "daily.json"
MONTHS = [str(m) for m in pd.period_range("2020-01", "2021-12", freq="M")]
FUT = "data/futures/um/monthly/klines/"


def main() -> None:
    spot = {x[:-4] for x in rv._ls("data/spot/monthly/klines/") if x.endswith("USDT")}
    fut = [x[:-4] for x in rv._ls(FUT) if x.endswith("USDT") and x.isascii()]
    keep = [s for s in fut if (s in spot or rv._base(s) in spot) and s not in rv.NOT_COINS]
    with ThreadPoolExecutor(16) as ex:
        f1 = dict(zip(keep, ex.map(lambda s: rv._ls(f"{FUT}{s}USDT/1d/"), keep)))
        keep = [s for s in keep if f1[s] and f1[s][0][-11:-4] <= MONTHS[-1]]
        sp = dict(zip(keep, ex.map(lambda s: rv._ls(f"data/spot/monthly/klines/{s if s in spot else rv._base(s)}USDT/1d/"), keep)))
        jobs = [(s, n) for s in keep for n in f1[s] if n[-11:-4] <= MONTHS[-1]]
        got = list(ex.map(lambda j: rv._file(f"{rv.GET}{FUT}{j[0]}USDT/1d/{j[1]}", rv.K1D / j[0] / j[1]), jobs))
    files = {n: h for (_, n), h in zip(jobs, got)}
    V = {}
    for s, n in jobs:
        d = ss._zip_csv(rv.K1D / s / n, usecols=range(8), names=ss.D.COLS)
        V.setdefault(s, []).append(pd.Series(d.qv.astype(float).to_numpy(), pd.to_datetime(d.open_time.astype("int64"), unit="ms")))
    Q = pd.DataFrame({s: (y := pd.concat(v))[~y.index.duplicated()].sort_index() for s, v in V.items()})
    Q = Q.reindex(pd.date_range(Q.index[0], Q.index[-1]))
    holes = {s: [str(d.date()) for d in Q.index[(Q.index >= Q[s].first_valid_index()) & (Q.index <= Q[s].last_valid_index()) & Q[s].isna()]] for s in Q}
    first = {s: sp[s][0][-11:-4] for s in keep if sp[s]}
    uni, size = {}, {}
    for m in MONTHS:
        q = Q[Q.index < m].iloc[-rv.AGE:]
        if len(q) < rv.AGE:
            continue
        ok, med = (q.fillna(0) > 0).all(), q.iloc[-30:].median()
        el = sorted((s for s in q if ok[s] and s not in rv.OLD and first.get(s, "9") < m), key=lambda s: (-med[s], s))
        n = min(30, len(el) // 10 * 10)
        size[m] = (len(el), n, sum(bool(ok[s]) for s in rv.OLD if s in ok))
        if n:
            uni[m] = el[:n]
    UNI.write_text(json.dumps(uni, indent=0) + "\n")
    META.write_text(json.dumps({"files": files, "spot_from": first, "missing_days": {s: v for s, v in holes.items() if v}}, indent=0) + "\n")
    print("coins with files by 2021-12:", len(keep), "first day", Q.index[0])
    print("missing days:", {s: v for s, v in holes.items() if v})
    for m, v in size.items():
        print(m, "eligible %d, listed %d, original ten eligible %d" % v)
    print(len({s for v in uni.values() for s in v}), "coins listed at least once")


if __name__ == "__main__":
    main()
