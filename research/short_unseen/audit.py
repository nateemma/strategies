"""118, after the verdict: where the short's profit comes from. Reported, not judged.

    PYTHONPATH=.:evaluation:NNNC:utils ../../.venv/bin/python -m research.short_unseen.audit
"""
import json

import numpy as np
import pandas as pd

from research.short_unseen import su


def parts(old: bool) -> pd.DataFrame:
    """each short's return = average short of the period + how good its moment was for all listed coins + how it beat them"""
    out = []
    for c in su.CLOCKS:
        G = su.grid(c, old)
        row = np.arange(len(G["t"]))[:, None]
        y = pd.DataFrame(np.where(G["live"], G["y"], np.nan)[row, G["slot"]], G["t"])
        now = y.mean(axis=1)
        d = su.table(G)
        d["drift"] = d.era.map(y.stack().groupby(G["era"][G["t"].get_indexer(y.stack().index.get_level_values(0))]).mean())
        d["moment"] = now.reindex(d.open).to_numpy() - d.drift
        d["coin_pick"] = d.y - d.drift - d.moment
        out.append(d)
    return pd.concat(out)


def main() -> None:
    out = {}
    for nm, old in (("unseen", False), ("old_ten", True)):
        d, r, books = parts(old), {}, 4 if old else 12
        for e, (_, _, n) in su.ERA.items():
            q = d[d.era == e]
            W = 9 * q.groupby(q.open.dt.to_period("W"))[["y", "drift", "moment", "coin_pick"]].sum() / n / books
            g = np.random.default_rng(1)
            b = np.array([W.to_numpy()[g.integers(0, len(W), len(W))].sum(axis=0) for _ in range(2000)])
            r[e] = {k: {"yr_pct": round(float(W[k].sum()), 1), "weeks_resampled_5_95": np.quantile(b[:, i], [.05, .95]).round(1).tolist()} for i, k in enumerate(W)}
        out[nm] = r
    (su.OUT / "audit.json").write_text(json.dumps(out, indent=1) + "\n")
    for nm, r in out.items():
        for e, v in r.items():
            print(nm, e, {k: (x["yr_pct"], *x["weeks_resampled_5_95"]) for k, x in v.items()})


if __name__ == "__main__":
    main()
