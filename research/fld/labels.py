"""059 labels (FR-012, research R7): label kinds from future-path statistics, the pre-registered grid, state
conditioning, and the CCA-proposed label rule. Every label is 0 / 1 / 2 with -1 unknown; class 2 is the scored
(long / high-volatility) class, scored BUY vs rest (long-only, FR-016)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from research.fld.registry import label_kind, register_label_kind


def _sv(F: pd.DataFrame, h: int) -> np.ndarray:
    return F["sigma96"].to_numpy(float) * np.sqrt(h)


def _three(up: np.ndarray, dn: np.ndarray, known: np.ndarray) -> np.ndarray:
    y = np.where(up, 2, np.where(dn, 0, 1)).astype(np.int8)
    return np.where(known, y, -1).astype(np.int8)


def dir_abs(F, h, **_):
    r, s = F[f"ret_{h}"].to_numpy(float), _sv(F, h)
    return _three(r > 0.25 * s, r < -0.25 * s, np.isfinite(r) & np.isfinite(s))


def dir_vs(F, h, k=1.0, **_):
    r, s = F[f"ret_{h}"].to_numpy(float), _sv(F, h)
    return _three(r > k * s, r < -k * s, np.isfinite(r) & np.isfinite(s))


def dir_mkt(F, h, **_):
    m = F[f"mkt_rel_{h}"].to_numpy(float)
    return _three(m > 0.5, m < -0.5, np.isfinite(m))


def dir_xs(F, h, **_):
    q = F[f"xs_rank_{h}"].to_numpy(float)
    return _three(q >= 2 / 3, q <= 1 / 3, np.isfinite(q))


def bfirst(F, h, k=1, **_):
    b = F[f"bfirst_{h}_k{int(k)}"].to_numpy(float)
    return _three(b > 0, b < 0, np.isfinite(b))


def vol_up(F, h, **_):
    rv, sig = F[f"rv_{h}"].to_numpy(float), F["sigma96"].to_numpy(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        q = rv / sig
    return _three(q > 1.25, q < 0.8, np.isfinite(q))


def range_hit(F, h, **_):
    g, s = F[f"rng_{h}"].to_numpy(float), _sv(F, h)
    known = np.isfinite(g) & np.isfinite(s)
    return np.where(known, np.where(g > 2 * s, 2, 0), -1).astype(np.int8)


for _n, _f, _t in (("dir_abs", dir_abs, "direction"), ("dir_vs", dir_vs, "direction"), ("dir_mkt", dir_mkt, "direction"),
                   ("dir_xs", dir_xs, "direction"), ("bfirst", bfirst, "direction"), ("vol_up", vol_up, "volatility"),
                   ("range_hit", range_hit, "volatility")):
    register_label_kind(_n, _f, _t)


@dataclass(frozen=True)
class Label:
    name: str
    kind: str
    h: int
    params: tuple = ()
    state: str = "all"
    source: str = "grid"

    @property
    def type(self) -> str:
        return "direction" if self.kind.startswith("cca") else label_kind(self.kind).type

    def values(self, F: pd.DataFrame) -> np.ndarray:
        y = label_kind(self.kind).fn(F, self.h, **dict(self.params))
        if self.state != "all":
            y = np.where(F[self.state].to_numpy(bool), y, -1).astype(np.int8)
        return y

    def for_fold(self, fold_id: str, F: pd.DataFrame) -> np.ndarray:
        return self.values(F)


def grid(spec: dict) -> list[Label]:
    """the pre-registered grid (preregistration.json "grid")."""
    out = []
    for g in spec["kinds"]:
        for params in g.get("params", [{}]):
            for h in g["horizons"]:
                for state in g.get("states", ["all"]):
                    if state != "all" and h not in g.get("state_horizons", g["horizons"]):
                        continue
                    tag = "".join(f"_{k}{v}" for k, v in params.items())
                    out.append(Label(f"{g['kind']}{tag}_h{h}_{state}", g["kind"], h, tuple(sorted(params.items())), state))
    return out


def proposed_values(v: np.ndarray, train_rows: np.ndarray) -> np.ndarray:
    """research R3: a proposed label is the tercile split of a combination's training-span distribution."""
    lo, hi = np.nanpercentile(v[train_rows], [100 / 3, 200 / 3])
    return _three(v >= hi, v <= lo, np.isfinite(v))


def leak_check(lab: Label, frames: dict[str, pd.DataFrame], pair: str, ks=(2000, 3000, 4000)) -> dict:
    """a label kind (unconditioned: states are declared present-state masks) may change at bar t only for
    t in [k - h, k + 96] when bar k is perturbed (its future window, its reference bar, and sigma96's trailing window);
    anything else means the kind reads the past and is refused (FR-002, user story 4)."""
    from research.fld import future as FU

    base_lab = Label(lab.name, lab.kind, lab.h, lab.params, "all", lab.source)

    def lab_of(fr):
        t = FU.cross_sectional({p: pd.concat([FU.per_pair(f), FU.states(f).drop(columns="date")], axis=1)
                                for p, f in fr.items()})[pair]
        return base_lab.values(t)

    y0 = lab_of(frames)
    bad, changed = [], 0
    for k in ks:
        pf = dict(frames)
        f = frames[pair].copy()
        for col in ("open", "high", "low", "close"):
            f.loc[k, col] *= 1.05
        f.loc[k, "volume"] = f.loc[k, "volume"] * 2 + 1
        pf[pair] = f
        ch = np.flatnonzero(lab_of(pf) != y0)
        changed += len(ch)
        bad += [int(x) for x in ch[(ch < k - lab.h) | (ch > k + FU.SIGMA_N)][:5]]
    return {"pass": not bad, "changed": changed, "outside": bad}
