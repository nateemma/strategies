"""054: generate the depth-sizer arm classes and fold plans (preregistration.json). Runs nothing.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.depth_sizer.build

Needs shares.json. Writes NNNC/NNNC_D3*.py (+ .json copied from NNNC_W_FREE.json) and
evaluation/folds/plan_<run id>.json for the six run ids.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from research.depth_sizer import common as C

HEAD = "# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301\n# type: ignore\n"
DOC = "(feature 054, research/depth_sizer/build.py; GENERATED, preregistration.json)"
FEAT = 'str(Path(__file__).resolve().parents[1] / "research" / "depth_gate" / "results" / "hist_depth.feather")'
B150W, B150W35 = "user_data/strategies/config/config_wf_b150w.json", "user_data/strategies/config/config_wf_b150w35.json"

#: run id -> (class, folds, config, source plan)
RUNS = {
    "d3_neutral_b150w": ("NNNC_D3_FREE_NEUTRAL", ("f00", "f08"), B150W, "plan_w_free_b150w.json"),
    "d3_free_b150w": ("NNNC_D3_FREE", C.FOLDS, B150W, "plan_w_free_b150w.json"),
    "d3_placebo_b150w": ("NNNC_D3_FREE_PLACEBO", C.FOLDS, B150W, "plan_w_free_b150w.json"),
    "w_free_b150w35": ("NNNC_W_FREE", C.FOLDS, B150W35, "plan_w_free_b150w.json"),
    "bs_free_b150w35": ("NNNC_BS_FREE", C.FOLDS, B150W35, "plan_bs_free_b150w.json"),
    "d3bs_free_b150w35": ("NNNC_D3BS_FREE", C.FOLDS, B150W35, "plan_w_free_b150w.json"),
}


SHARE_FILE = 'str(Path(__file__).resolve().parents[1] / "research" / "depth_sizer" / "results" / "shares_t90.feather")'
#: amendment 2 (D3_VARIANT=t90): the same arms on trailing 90-day shares
RUNS_T90 = {
    "d3_neutral_t90_b150w": ("NNNC_D3_FREE_NEUTRAL_T90", ("f00", "f08"), B150W, "plan_w_free_b150w.json"),
    "d3_free_t90_b150w": ("NNNC_D3_FREE_T90", C.FOLDS, B150W, "plan_w_free_b150w.json"),
    "d3_placebo_t90_b150w": ("NNNC_D3_FREE_PLACEBO_T90", C.FOLDS, B150W, "plan_w_free_b150w.json"),
    "d3bs_free_t90_b150w35": ("NNNC_D3BS_FREE_T90", C.FOLDS, B150W35, "plan_w_free_b150w.json"),
}


def classes_t90() -> dict:
    ds = f"    DEPTH_FEATURE = {FEAT}\n    DEPTH_SHARE_FILE = {SHARE_FILE}\n"
    return {
        "NNNC_D3_FREE_T90": ("the D3 depth sizer on w_free, trailing 90-day shares", "(DepthSizerMixin, NNNC_W_FREE)", ds),
        "NNNC_D3_FREE_NEUTRAL_T90": ("instrument arm: NNNC_D3_FREE_T90 with weights (1, 1) -- must equal w_free",
                                     "(DepthSizerMixin, NNNC_W_FREE)", ds + "    DEPTH_WEIGHTS = (1.0, 1.0)\n"),
        "NNNC_D3_FREE_PLACEBO_T90": ("placebo arm on trailing 90-day shares", "(DepthSizerMixin, NNNC_W_FREE)",
                                     ds + '    DEPTH_SOURCE = "placebo"\n'),
        "NNNC_D3BS_FREE_T90": ("joint depth x burst sizer on w_free, trailing 90-day shares",
                               "(DepthSizerMixin, NNNC_BS_FREE)", ds + "    DEPTH_WITH_BURST = True\n"),
    }


def _d(d: dict) -> str:
    return "{\n" + "".join(f"        {k!r}: {v!r},\n" for k, v in d.items()) + "    }"


def classes(sh: dict) -> dict:
    ds = f"    DEPTH_FEATURE = {FEAT}\n    DEPTH_SHARES = {_d(sh['DEPTH_SHARES'])}\n"
    dj = f"    DEPTH_FEATURE = {FEAT}\n    DEPTH_JOINT = {_d({k: tuple(v) for k, v in sh['DEPTH_JOINT'].items()})}\n" \
         "    DEPTH_WITH_BURST = True\n"
    return {
        "NNNC_D3_FREE": ("the D3 market-depth sizer on w_free", "(DepthSizerMixin, NNNC_W_FREE)", ds),
        "NNNC_D3_FREE_NEUTRAL": ("instrument arm: NNNC_D3_FREE with weights (1, 1) -- must equal w_free",
                                 "(DepthSizerMixin, NNNC_W_FREE)", ds + "    DEPTH_WEIGHTS = (1.0, 1.0)\n"),
        "NNNC_D3_FREE_PLACEBO": ("placebo arm: the same stake rule on a seeded hash of the bar at the same share",
                                 "(DepthSizerMixin, NNNC_W_FREE)", ds + '    DEPTH_SOURCE = "placebo"\n'),
        "NNNC_D3BS_FREE": ("joint depth x burst sizer on w_free", "(DepthSizerMixin, NNNC_BS_FREE)", dj),
    }


def write_classes(sh: dict) -> None:
    for name, (doc, bases, body) in (classes_t90() if C.VARIANT == "t90" else classes(sh)).items():
        base = bases.split(", ")[1].rstrip(")")
        (C.STRAT / "NNNC" / f"{name}.py").write_text(
            f'{HEAD}"""{doc} {DOC}."""\n\nimport sys\nfrom pathlib import Path\n\n'
            "sys.path.append(str(Path(__file__).parent))\n\n"
            f"from _depth_sizer import DepthSizerMixin  # noqa: E402\nfrom {base} import {base}  # noqa: E402\n\n\n"
            f"class {name}{bases}:\n{body}")
        bj = json.loads((C.STRAT / "NNNC" / "NNNC_W_FREE.json").read_text())
        bj["strategy_name"] = name
        (C.STRAT / "NNNC" / f"{name}.json").write_text(json.dumps(bj, indent=4) + "\n")


def write_plans() -> dict:
    out = {}
    for rid, (cls, folds, cfg, src) in (RUNS_T90 if C.VARIANT == "t90" else RUNS).items():
        sp = json.loads((C.FOLDS_DIR / src).read_text())
        p = {k: v for k, v in sp.items() if k not in ("folds", "note", "derived_from")}
        p.update(run_id=rid, base_strategy=cls, config=cfg, derived_from=src,
                 note=f"054 depth sizer arm {rid} (research/depth_sizer/{C.PREREG.name})")
        p["folds"] = [dict(f, strategy_class=f"{cls}_{f['fold_id']}", arm_tag=f"{rid}_{f['fold_id']}", status="planned")
                      for f in sp["folds"] if f["fold_id"] in folds]
        if "thresholds" in sp:
            p["thresholds"] = {k: v for k, v in sp["thresholds"].items() if k in folds}
        if len(p["folds"]) != len(folds):
            raise SystemExit(f"REFUSED: {rid}: {len(p['folds'])} folds, expected {len(folds)}")
        (C.FOLDS_DIR / f"plan_{rid}.json").write_text(json.dumps(p, indent=1) + "\n")
        out[rid] = len(p["folds"])
    return out


def check() -> dict:
    """Every arm keeps NNNC_W_FREE's model key and width cuts (models are reused, never retrained)."""
    import importlib

    from research.nnmt.build_arms import key_of

    for m in [m for m in sys.modules if m.startswith(("NNNC_D3", "_depth_sizer"))]:
        del sys.modules[m]
    kb, keys, bad = key_of("NNNC_W_FREE"), {}, []
    base = importlib.import_module("NNNC_W_FREE").NNNC_W_FREE
    arms = ("NNNC_D3_FREE", "NNNC_D3_FREE_NEUTRAL", "NNNC_D3_FREE_PLACEBO", "NNNC_D3BS_FREE")
    for arm in (tuple(a + "_T90" for a in arms) if C.VARIANT == "t90" else arms):
        keys[arm] = key_of(arm)
        if keys[arm] != kb:
            bad.append(f"model key {arm} {keys[arm]} != NNNC_W_FREE {kb}")
        a = getattr(importlib.import_module(arm), arm)
        if a.WIDTH_CUTS != base.WIDTH_CUTS:
            bad.append(f"WIDTH_CUTS {arm}")
        if a.DEPTH_SHARE_FILE:
            if not Path(a.DEPTH_SHARE_FILE).is_file():
                bad.append(f"{arm}: DEPTH_SHARE_FILE missing")
        else:
            table = a.DEPTH_JOINT if a.DEPTH_WITH_BURST else a.DEPTH_SHARES
            bad += [f"{arm}: no share for {k}" for k in base.WIDTH_CUTS if k not in table]
    if bad:
        raise SystemExit("REFUSED:\n  " + "\n  ".join(bad))
    return keys


def main() -> int:
    sh = json.loads(C.SHARES.read_text())
    if sh["feature_sha256"] != C.sha256(C.FEATURE):
        print("REFUSED: hist_depth.feather changed since shares.json")
        return 2
    if C.VARIANT == "t90" and json.loads((C.HERE / "shares_t90.json").read_text())["sha256"] != C.sha256(C.SHARES_T90):
        print("REFUSED: shares_t90.feather changed since shares_t90.json")
        return 2
    write_classes(sh)
    print(write_plans(), check())
    return 0


if __name__ == "__main__":
    sys.exit(main())
