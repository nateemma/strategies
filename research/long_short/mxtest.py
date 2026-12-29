"""122 R9: are maker exits part of the base's defaults? HE2+S25 with the stronger volatility sizing (104) and NO maker exits on
Binance global prices, against the recorded run with them (gl_mxvt). Rule: specs/122-long-short-class/plan.md R9.

    PYTHONPATH=.:evaluation:NNNC:utils ../../.venv/bin/python -m research.long_short.mxtest build|read
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
STRAT = HERE.parents[1]
SRC, NEW = "gl_he2s25_{p}_{s}", "gl_vt_{p}_{s}"


def build() -> int:
    from research.venue_global import books as B

    for p in B.PERIODS:
        for s in B.SEEDS:
            q = copy.deepcopy(B.Y._plan(SRC.format(p=p, s=s)))
            src = q["base_strategy"].removesuffix("_GL")
            base, r = f"{src}VT_GL", NEW.format(p=p, s=s)
            (B.NNNC / f"{base}.py").write_text(
                "# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301\n# type: ignore\n"
                f'"""{base}: {src} with 104\'s volatility sizing and no maker exits (research/long_short/mxtest.py; GENERATED)."""\n'
                "import sys\nfrom pathlib import Path\n\nsys.path.append(str(Path(__file__).parent))\n\n"
                f"from _vol_tilt import VolTiltMixin  # noqa: E402\nfrom {src} import {src}  # noqa: E402\n\n\n"
                f"class {base}(VolTiltMixin, {src}):\n    VS_ON = True\n"
                f"    MODEL_KEY_IGNORED = VolTiltMixin.MODEL_KEY_IGNORED + {src}.MODEL_KEY_IGNORED\n"
                f"    MODEL_KEY_METHODS_IGNORED = VolTiltMixin.MODEL_KEY_METHODS_IGNORED + {src}.MODEL_KEY_METHODS_IGNORED\n")
            for k in ("validated", "validation_errors", "stress_test_note"):
                q.pop(k, None)
            q.update(run_id=r, base_strategy=base, derived_from=SRC.format(p=p, s=s), note="122 R9 maker-exit test")
            for f in q["folds"]:
                f.update(strategy_class=f"{base}_{f['fold_id']}", arm_tag=f"{r}_{f['fold_id']}", status="planned")
            B.Y._write(r, q)
            bad = [f["fold_id"] for f in q["folds"] if B.GT._key(r, f["fold_id"], s) != B.GT._key(SRC.format(p=p, s=s), f["fold_id"], s)]
            print(r, "model keys differing:", bad or "none")
            if bad:
                return 1
    return 0


def read() -> int:
    from research.venue_global import readout as RO

    out: dict = {"rule": "without maker exits is the default if its mean of early and late is at least as high and its 2022 is within the goals", "seeds": {}}
    for s in RO.B.SEEDS:
        row = {}
        for p in RO.B.PERIODS:
            r = NEW.format(p=p, s=s)
            RO.mk.BOOKS[r] = (r, s)
            t = RO.M1.trades(r)
            h = RO.M1.trades(SRC.format(p=p, s=s))
            # instrument: same entries as HE2+S25 almost everywhere, sizes differ
            m = t.merge(h[["pair", "open_date", "stake_amount"]], on=["pair", "open_date"], suffixes=("", "_h"))
            row[p] = {"entries_shared": round(len(m) / len(h), 3), "stakes_changed": round(float((abs(m.stake_amount / m.stake_amount_h - 1) > .02).mean()), 3),
                      **RO._metrics(t, RO.net_global(t, True), p)}
        out["seeds"][s] = row
    ref = json.loads((RO.OUT / "results.json").read_text())["summary"]["mxvt"]["global"]
    mean = lambda p, k: round(sum(v[p][k] for v in out["seeds"].values()) / 2, 2)  # noqa: E731
    new = {"early": mean("wf", "early"), "late": mean("wf", "late"), "y2022": mean("y22", "y2022"), "dd2022": mean("y22", "dd2022"), "f15_total": mean("f15", "f15_total")}
    out["without"], out["with"] = new, {k: ref[k] for k in new}
    ok = all(v[p]["entries_shared"] > .85 and v[p]["stakes_changed"] > .5 for v in out["seeds"].values() for p in ("wf", "y22"))
    out["instrument_pass"] = ok
    out["default"] = "INCONCLUSIVE" if not ok else "without" if new["early"] + new["late"] >= ref["early"] + ref["late"] and new["y2022"] >= -15 and new["dd2022"] <= 25 else "with"
    (HERE / "out" / "mxtest.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(json.dumps(out, indent=1, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit({"build": build, "read": read}[sys.argv[1]]())
