"""122 SC-003 and the signal half of SC-001: the strategy's short signal equals 118's on every coin, check and hour, and does not
change when the data is cut off at the check.

    PYTHONPATH=.:evaluation:NNNC:utils:LongShort ../../.venv/bin/python -m research.long_short.signals
"""
import json
from pathlib import Path

import pandas as pd

from _short_side import BAR, short_signal
from research.short_unseen import su


def main() -> int:
    r = {"checks": 0, "signals": 0, "differing": 0, "cut_tested": 0, "cut_signals": 0, "cut_differing": 0}
    for s in [*su.ss.SYMS, *su.grid(0)["names"]]:
        c = su.raw(s)[0].close.copy()
        c.index = c.index.as_unit("ns")
        for k in su.CLOCKS:
            a, b = short_signal(c, k), su.coin(s, k).sig
            x = a.reindex(b.index - BAR).fillna(False).astype(bool).to_numpy()
            r["checks"] += len(b)
            r["signals"] += int(b.sum())
            r["differing"] += int((x != b.to_numpy(bool)).sum())
            on, off = b.index[b.to_numpy(bool)], b.index[~b.to_numpy(bool)]
            for t in [*on[len(on) // 3:][:1], *on[-1:], *off[-1:]]:      # the last bar of data cut at that check
                cut = short_signal(c[c.index < t], k)
                r["cut_tested"] += 1
                r["cut_signals"] += int(b.loc[t])
                r["cut_differing"] += bool(cut.iloc[-1]) != bool(b.loc[t])
    r["pass"] = r["differing"] == 0 and r["cut_differing"] == 0 and r["cut_tested"] >= 300
    (Path(__file__).parent / "out" / "signals.json").write_text(json.dumps(r, indent=1) + "\n")
    print(json.dumps(r))
    return 0 if r["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
