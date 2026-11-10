"""046 T006: the burst-sizer arm classes and plans; model keys and width cuts asserted.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.burst_sizer.build

Needs shares.json (research.burst_sizer.shares). Writes NNNC/NNNC_BS_*.py (+ .json copied from the base's)
and evaluation/folds/plan_<run id>.json for every arm in common.ARMS. Runs nothing.
"""
from __future__ import annotations

import importlib
import json
import sys

from research.burst_sizer import common as C

HEAD = "# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301\n# type: ignore\n"
DOC = "(feature 046, research/burst_sizer/build.py; GENERATED, preregistration.json)"


def _shares_repr(d: dict) -> str:
    return "{\n" + "".join(f"        {k!r}: {v!r},\n" for k, v in d.items()) + "    }"


def classes(sh: dict) -> dict:
    wf, y22 = _shares_repr(sh["BURST_SHARES"]), _shares_repr(sh["BURST_SHARES_Y22"])
    return {
        "NNNC_BS_FREE": ("the dymi_period burst sizer on the model-free w_free book",
                         "NNNC_W_FREE", f"    BURST_SHARES = {wf}\n"),
        "NNNC_BS_FREE_NEUTRAL": ("instrument arm: NNNC_BS_FREE with weights (1, 1) -- must equal w_free",
                                 "NNNC_W_FREE", f"    BURST_SHARES = {wf}\n    BURST_WEIGHTS = (1.0, 1.0)\n"),
        "NNNC_BS_FREE_PLACEBO": ("placebo arm: the same stake rule on a seeded hash flag at the same share",
                                 "NNNC_W_FREE", f"    BURST_SHARES = {wf}\n    BURST_SOURCE = \"placebo\"\n"),
        "NNNC_BS_FREE_Y22": ("the burst sizer on the 2022 width book (E0, descriptive model side)",
                             "NNNC_W_FREE_Y22", f"    BURST_SHARES = {y22}\n"),
        "NNNC_BS_CS_FREE": ("exploratory: the burst multiplier on top of cs_free's ARO agree/disagree weight",
                            "NNNC_CS_FREE", f"    BURST_SHARES = {wf}\n"),
    }


def write_classes(sh: dict) -> None:
    for name, (doc, base, body) in classes(sh).items():
        (C.STRAT / "NNNC" / f"{name}.py").write_text(
            f'{HEAD}"""{doc} {DOC}."""\n\nimport sys\nfrom pathlib import Path\n\n'
            "sys.path.append(str(Path(__file__).parent))\n\n"
            f"from _burst_sizer import BurstSizerMixin  # noqa: E402\nfrom {base} import {base}  # noqa: E402\n\n\n"
            f"class {name}(BurstSizerMixin, {base}):\n{body}")
        bj = json.loads((C.STRAT / "NNNC" / f"{base}.json").read_text())
        bj["strategy_name"] = name
        (C.STRAT / "NNNC" / f"{name}.json").write_text(json.dumps(bj, indent=4) + "\n")


def write_plans() -> dict:
    out = {}
    for run_id, (cls, src, folds) in C.ARMS.items():
        sp = json.loads((C.E0_SRC_PLAN if src == "E0" else C.FOLDS_DIR / src).read_text())
        p = {k: v for k, v in sp.items() if k not in ("folds", "note", "derived_from")}
        p.update(run_id=run_id, base_strategy=cls,
                 note=f"046 burst sizer arm {run_id} (research/burst_sizer/preregistration.json)",
                 derived_from=src if src != "E0" else str(C.E0_SRC_PLAN.relative_to(C.STRAT)))
        p["folds"] = [dict(f, strategy_class=f"{cls}_{f['fold_id']}", arm_tag=f"{run_id}_{f['fold_id']}",
                           status="planned") for f in sp["folds"] if f["fold_id"] in folds]
        if "thresholds" in sp:
            p["thresholds"] = {k: v for k, v in sp["thresholds"].items() if k in folds}
        if len(p["folds"]) != len(folds):
            raise SystemExit(f"REFUSED: {run_id}: {len(p['folds'])} folds, expected {len(folds)}")
        (C.FOLDS_DIR / f"plan_{run_id}.json").write_text(json.dumps(p, indent=1) + "\n")
        out[run_id] = len(p["folds"])
    return out


def write_variant_plans() -> dict:
    """The amendment: each v1 plan (w_free's own included) re-labelled with SUFFIX on the variant's config."""
    v, out = C.VARIANTS[C.VARIANT], {}
    for base in v["runs"]:
        sp = C.plan(base)
        rid = C.R(base)
        p = dict(sp, run_id=rid, config=v["config"], derived_from=f"plan_{base}.json",
                 note=f"046 amendment {C.VARIANT}: {base} on {v['config']} (research/burst_sizer/{C.PREREG.name})")
        p["folds"] = [dict(f, arm_tag=f"{rid}_{f['fold_id']}", status="planned") for f in sp["folds"]]
        (C.FOLDS_DIR / f"plan_{rid}.json").write_text(json.dumps(p, indent=1) + "\n")
        out[rid] = len(p["folds"])
    return out


def check() -> dict:
    from research.nnmt.build_arms import key_of

    for m in [m for m in sys.modules if m.startswith(("NNNC_BS_", "_burst_sizer"))]:
        del sys.modules[m]
    pairs = {"NNNC_BS_FREE": "NNNC_W_FREE", "NNNC_BS_FREE_NEUTRAL": "NNNC_W_FREE",
             "NNNC_BS_FREE_PLACEBO": "NNNC_W_FREE", "NNNC_BS_FREE_Y22": "NNNC_W_FREE_Y22",
             "NNNC_BS_CS_FREE": "NNNC_CS_FREE"}
    keys, bad = {}, []
    for arm, base in pairs.items():
        ka, kb = key_of(arm), key_of(base)
        keys[arm] = ka
        if ka != kb:
            bad.append(f"model key {arm} {ka} != {base} {kb}")
        a, b = (getattr(importlib.import_module(n), n) for n in (arm, base))
        if a.WIDTH_CUTS != b.WIDTH_CUTS:
            bad.append(f"WIDTH_CUTS {arm} != {base}")
        for k in a.WIDTH_CUTS if arm != "NNNC_BS_FREE_Y22" else (C.E0_KEY,):
            if k in b.WIDTH_CUTS and k not in a.BURST_SHARES:
                bad.append(f"{arm}: no BURST_SHARES for {k}")
    if bad:
        raise SystemExit("REFUSED:\n  " + "\n  ".join(bad))
    return keys


def main() -> int:
    if not C.SHARES.exists():
        print("REFUSED: run research.burst_sizer.shares first")
        return 2
    sh = json.loads(C.SHARES.read_text())
    if C.VARIANT:
        plans = write_variant_plans()
    else:
        write_classes(sh)
        plans = write_plans()
    keys = check()
    print(json.dumps({"plans": plans, "model_keys": keys}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
