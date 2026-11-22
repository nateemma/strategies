"""073 story 2: run the 059 label screen (research/fld) on Kraken candles WITHOUT editing research/fld or research/flh
(flh's input-cache hash covers its own source bytes, so an edit would re-key the running m1 matrix's caches; and that
hash does NOT cover the data, so a Kraken run must never share binance.us caches). At runtime this launcher:
  * points Provider's freqtrade config datadir at user_data/data/kraken_priced (a config-file datadir is ignored by
    freqtrade's loader -- see the 072 lesson -- so the loaded config is overridden after load);
  * redirects research/flh's cache to research/flh/cache_kraken and research/fld's cache/results to
    research/fld/cache_kraken / research/fld/results_kraken (the early-verdict commit gate follows the new path).
Every command of `python -m research.fld` works the same:

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.venue_kraken.fld_kraken <fld command ...>
"""
from __future__ import annotations

import sys
from pathlib import Path

STRAT = Path(__file__).resolve().parents[2]
DATADIR = STRAT.parents[1] / "user_data" / "data" / "kraken_priced"


def install() -> None:
    import research.fld.runner as R
    import research.fld.verdict as V
    import research.flh.inputs as FI

    FI.CACHE = FI.CACHE.with_name("cache_kraken")
    R.CACHE = R.HERE / "cache_kraken"
    R.RESULTS = R.HERE / "results_kraken"
    V.EARLY, V.FINAL = R.RESULTS / "verdict_early.json", R.RESULTS / "verdict.json"
    R.RESULTS.mkdir(parents=True, exist_ok=True)
    init = FI.Provider.__init__

    def __init__(self, cls, config=FI.CONFIG):
        init(self, cls, config)
        self.cfg["datadir"] = DATADIR
        if hasattr(self.strat, "config"):
            self.strat.config["datadir"] = DATADIR

    FI.Provider.__init__ = __init__


def main(argv) -> int:
    install()
    from research.fld.__main__ import main as fld_main

    return fld_main(argv)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
