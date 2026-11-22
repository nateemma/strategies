"""073 Story 7a (specs/073-move-to-kraken, research R5): a local 15m candle store for venues whose candle endpoint returns
only a short tail (Kraken: the last 720 bars, while NNNC needs ~920+ at startup).

The store is one feather per pair (<root>/<BASE>_<QUOTE>-15m.feather). `seed` copies history from existing feathers;
`update` fetches the venue's recent candles (public endpoint, no keys) and appends only CLOSED bars, after checking that
the overlap with the stored tail agrees (relative OHLC diff <= 1e-6); a disagreeing overlap is refused, never
overwritten. `load(pair, n)` returns the last n bars. Strategy-agnostic; wiring into a bot's startup is a separate,
default-off step (Phase C).

    python -m utils.HistoryStore seed   <root> <src_dir> <PAIR> [<src_name>]
    python -m utils.HistoryStore update <root> <exchange> <PAIR> ...
    python -m utils.HistoryStore check  <root> <PAIR> ...        # contiguous bars ending at the last closed bar
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

TF = "15min"
COLS = ["date", "open", "high", "low", "close", "volume"]


class OverlapMismatch(RuntimeError):
    pass


class HistoryStore:
    def __init__(self, root: str | Path):
        self.root = Path(root)

    def path(self, pair: str) -> Path:
        return self.root / f"{pair.replace('/', '_')}-15m.feather"

    def load(self, pair: str, n: int | None = None) -> pd.DataFrame:
        d = pd.read_feather(self.path(pair))
        d["date"] = pd.to_datetime(d["date"], utc=True)
        return d.tail(n).reset_index(drop=True) if n else d

    def seed(self, pair: str, src: Path) -> int:
        d = pd.read_feather(src)[COLS]
        d["date"] = pd.to_datetime(d["date"], utc=True)
        self.root.mkdir(parents=True, exist_ok=True)
        d.sort_values("date").drop_duplicates("date").reset_index(drop=True).to_feather(self.path(pair))
        return len(d)

    def append(self, pair: str, new: pd.DataFrame, now: pd.Timestamp | None = None) -> int:
        """append closed bars of `new` after the stored tail; refuse if the overlap disagrees"""
        now = now or pd.Timestamp.now(tz="UTC")
        new = new[COLS].copy()
        new["date"] = pd.to_datetime(new["date"], utc=True)
        new = new[new["date"] + pd.Timedelta(TF) <= now]                  # closed bars only
        old = self.load(pair)
        ov = old.merge(new, on="date", suffixes=("", "_n"))
        for c in ("open", "high", "low", "close"):
            bad = (ov[c] - ov[f"{c}_n"]).abs() > 1e-6 * ov[c].abs()
            if bad.any():
                raise OverlapMismatch(f"{pair}: {int(bad.sum())} overlapping bars disagree on {c} "
                                      f"(first {ov.loc[bad, 'date'].iloc[0]})")
        add = new[new["date"] > old["date"].max()]
        if len(add) and add["date"].iloc[0] - old["date"].max() > pd.Timedelta(TF):
            raise OverlapMismatch(f"{pair}: gap between stored tail {old['date'].max()} and new {add['date'].iloc[0]}")
        if len(add):
            pd.concat([old, add]).reset_index(drop=True).to_feather(self.path(pair))
        return len(add)

    def update(self, pair: str, exchange: str) -> int:
        import ccxt

        ex = getattr(ccxt, exchange)({"enableRateLimit": True, "timeout": 20000})
        rows = ex.fetch_ohlcv(pair, "15m", limit=720)
        return self.append(pair, pd.DataFrame(rows, columns=["ts", *COLS[1:]]).assign(
            date=lambda x: pd.to_datetime(x.ts, unit="ms", utc=True)))

    def contiguous_tail(self, pair: str, now: pd.Timestamp | None = None) -> int:
        """number of contiguous 15m bars ending at the last closed bar (0 if the store is stale)"""
        now = now or pd.Timestamp.now(tz="UTC")
        d = self.load(pair)
        last_closed = (now - pd.Timedelta(TF)).floor(TF)
        if d["date"].iloc[-1] != last_closed:
            return 0
        gaps = d["date"].diff().ne(pd.Timedelta(TF)).to_numpy().copy()
        gaps[0] = True
        return int(len(d) - max(i for i, g in enumerate(gaps) if g))


def main(argv) -> int:
    cmd, root, *rest = argv
    s = HistoryStore(root)
    if cmd == "seed":
        src, pair = Path(rest[0]), rest[1]
        name = rest[2] if len(rest) > 2 else f"{pair.replace('/', '_')}-15m.feather"
        print(pair, s.seed(pair, src / name), "bars seeded")
    elif cmd == "update":
        for p in rest[1:]:
            print(p, s.update(p, rest[0]), "bars appended")
    elif cmd == "check":
        for p in rest:
            print(p, s.contiguous_tail(p), "contiguous closed bars")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
