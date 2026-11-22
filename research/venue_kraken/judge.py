"""072 Kraken price test reading (preregistration.json): NNNC_MLX on Kraken candles (krk_mlx) vs binance.us candles
(bus_mlx, same code/device), Kraken costs applied offline per trade; parity of bus_mlx vs the stored GPU run sw_mlx_ctl.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.venue_kraken.judge
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARM, CONTROL, STORED = "krk_mlx", "bus_mlx", "sw_mlx_ctl"
WALLET = 10000


def main() -> int:
    import research.venue_price.judge as vp
    from research.wfilter.judge import trades

    a, c = trades(ARM), trades(CONTROL)
    doc = vp.read(a, c)
    for e, r in doc["halves"].items():                     # 071's read() scales %/yr by its 2500 wallet; restate at 10000
        for k in vp.FEES:
            r[f"arm_pct_per_year_{k}"] = round(100 * r[f"arm_net_{k}"] / WALLET / vp.YEARS[e], 2)
        r["control_pct_per_year_0.10"] = round(100 * r["control_net_0.10"] / WALLET / vp.YEARS[e], 2)
    try:
        s = trades(STORED)
        per = lambda t: t.groupby("fold_id").size().to_dict()
        doc["parity_vs_stored_gpu"] = {"stored_trades": per(s), "control_trades": per(c),
                                       "stored_net_0.10": round(float(vp.net_at(s, "binanceus_0.10").sum()), 2),
                                       "control_net_0.10": round(float(vp.net_at(c, "binanceus_0.10").sum()), 2)}
    except Exception as e:                                  # noqa: BLE001 -- parity is descriptive
        doc["parity_vs_stored_gpu"] = {"error": f"{type(e).__name__}: {e}"}
    (HERE / "verdict.json").write_text(json.dumps(doc, indent=1, default=str) + "\n")
    print(doc["reading"])
    for e, r in doc["halves"].items():
        print(e, r["trades"], {k: v for k, v in r.items() if "pct_per_year" in k})
    print("parity", json.dumps(doc["parity_vs_stored_gpu"])[:400])
    return 0


if __name__ == "__main__":
    sys.path[:0] = [str(HERE.parents[1]), str(HERE.parents[1] / "evaluation")]
    sys.exit(main())
