"""085 books: configs, _GL classes and plans for g03, HE2+S25, cs_aro, all3k and (B32, 2026-12-26) HE2+S25+MX, +MXVS, +MXVT on
Binance global prices (1m detail).

    PYTHONPATH=.:evaluation:NNNC ../../.venv/bin/python -m research.venue_global.books build|keys [book ...]
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
STRAT = HERE.parents[1]
ROOT = STRAT.parents[1]
sys.path[:0] = [str(STRAT), str(STRAT / "evaluation"), str(STRAT / "NNNC")]

from research.kraken_hold import y22 as Y  # noqa: E402  (plan writer with the 2022 stress-test validation rule)
from research.venue_kraken import g03_tree as GT  # noqa: E402

NNNC = STRAT / "NNNC"
DATADIR = "user_data/data/binance_global_priced"
CFG = {"taker": "user_data/strategies/config/config_wf_global_1m.json",
       "maker": "user_data/strategies/config/config_wf_global_mk_1m.json",
       "mkx": "user_data/strategies/config/config_wf_global_mkx_1m.json",
       "us": "user_data/strategies/config/config_wf_global_us_1m.json"}
CFG_SRC = {"taker": "config_wf_krk_1m.json", "maker": "config_wf_krk_mk_1m.json", "mkx": "config_wf_krk_mkx_1m.json", "us": "config_wf.json"}
PERIODS = ("wf", "y22", "f15")          # a new fold (e.g. f16) is added here once its models and source plans exist
SEEDS = (1, 2)
# book -> (config kind, {period: {seed: source run id}})
BOOKS = {
    "g03": ("taker", {"wf": {1: "kn_cs_aro_g03", 2: "kn_cs_aro_g03r2"}, "y22": {s: f"y22m_g03_{s}" for s in SEEDS},
                      "f15": {s: f"f15m_g03_{s}" for s in SEEDS}}),
    "he2s25": ("maker", {"wf": {1: "kn_he2s25_1m", 2: "kn_he2s25_1m_2"}, "y22": {s: f"y22m_he2s25_{s}" for s in SEEDS},
                         "f15": {s: f"f15m_he2s25_{s}" for s in SEEDS}}),
    "cs_aro": ("us", {"wf": {1: "cs_aro", 2: "cs_aro_r2"}, "y22": {1: "y22cs_aro", 2: "y22cs_aro_r2"},
                      "f15": {s: f"f15_cs_aro_{s}" for s in SEEDS}}),
    "all3k": ("us", {"wf": {1: "cs_aro_all3k", 2: "cs_aro_all3k_r2"}, "y22": {1: "y22cs_aro", 2: "y22cs_aro_r2"},
                     "f15": {s: f"f15_all3k_{s}" for s in SEEDS}}),
}
# HE2+S25 with maker exits (086), then with the volatility stake-up (096) and the stronger tilt (104); 096's Kraken pools
MXB = ("mx", "mxvs", "mxvt")
BOOKS |= {b: ("mkx", {"wf": {1: f"kn_he2s25{b}_1m", 2: f"kn_he2s25{b}_1m_2"}, "y22": {s: f"y22m_he2s25{b}_{s}" for s in SEEDS},
                      "f15": {s: f"f15m_he2s25{b}_{s}" for s in SEEDS}}) for b in MXB}
ALL3K_Y22 = "NNNC_CS_ARO_ALL3K_Y22"


def rid(book: str, period: str, seed: int) -> str:
    return f"gl_{book}_{period}_{seed}"


def _configs() -> None:
    for kind, src in CFG_SRC.items():
        txt = (STRAT / "config" / src).read_text()
        if kind == "us":     # config_wf.json has no datadir (binance.us default): add it and the 1m detail, as the krk configs do
            assert '"datadir"' not in txt and txt.count('  "exchange": {') == 1, src
            txt = txt.replace('  "exchange": {', f'  "datadir": "{DATADIR}",\n  "timeframe_detail": "1m",\n  "exchange": {{')
        else:
            assert txt.count('"datadir": "user_data/data/kraken_priced"') == 1, src
            txt = txt.replace('"datadir": "user_data/data/kraken_priced"', f'"datadir": "{DATADIR}"')
        (ROOT / CFG[kind]).write_text(f"// 085 Binance global comparison (research/venue_global/books.py; GENERATED): {src} "
                                      f"with datadir -> binance_global_priced{', + 1m detail' if kind == 'us' else ''}\n" + txt)


def _gl_class(base: str) -> str:
    """<base>_GL: the base unchanged, under its own name (its hold / bear-size logs never overwrite the source study's)"""
    name = f"{base}_GL"
    (NNNC / f"{name}.py").write_text(
        "# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301\n# type: ignore\n"
        f'"""{name}: {base} unchanged, for the 085 Binance global comparison (research/venue_global/books.py; GENERATED)."""\n'
        "import sys\nfrom pathlib import Path\n\nsys.path.append(str(Path(__file__).parent))\n\n"
        f"from {base} import {base}  # noqa: E402\n\n\nclass {name}({base}):\n    pass\n")
    j = NNNC / f"{base}.json"
    if j.is_file():
        d = json.loads(j.read_text())
        d["strategy_name"] = name
        (NNNC / f"{name}.json").write_text(json.dumps(d, indent=4) + "\n")
    return name


def _all3k_y22() -> None:
    """all3k in 2022: cs_aro's 2022 class (its width cut for the 2023-26-trained model) with all3k's stake rule"""
    (NNNC / f"{ALL3K_Y22}.py").write_text(
        "# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301\n# type: ignore\n"
        f'"""{ALL3K_Y22}: all3k (stake up to 3,000 / the fillable cap) in 2022, with NNNC_CS_ARO_Y22\'s width cut for the\n'
        '2023-26-trained model (085, research/venue_global/books.py; GENERATED)."""\n'
        "import sys\nfrom pathlib import Path\n\nsys.path.append(str(Path(__file__).parent))\n\n"
        "from NNNC_CS_ARO_ALL3K import NNNC_CS_ARO_ALL3K  # noqa: E402\nfrom NNNC_CS_ARO_Y22 import NNNC_CS_ARO_Y22  # noqa: E402\n\n\n"
        f"class {ALL3K_Y22}(NNNC_CS_ARO_ALL3K):\n    WIDTH_CUTS = NNNC_CS_ARO_Y22.WIDTH_CUTS\n")


def build(only: list) -> int:
    _configs()
    _all3k_y22()
    made = {}
    for book in only:
        kind, src = BOOKS[book]
        for period in PERIODS:
            for s in SEEDS:
                sp = Y._plan(src[period][s])
                p = copy.deepcopy(sp)
                base = ALL3K_Y22 if (book == "all3k" and period == "y22") else sp["base_strategy"]
                gl = made.get(base) or _gl_class(base)
                made[base] = gl
                r = rid(book, period, s)
                for k in ("validated", "validation_errors", "stress_test_note"):
                    p.pop(k, None)
                p.update(run_id=r, base_strategy=gl, config=CFG[kind], derived_from=src[period][s],
                         note=f"085 Binance global comparison: {book} {period} seed {s} on Binance global prices, 1m detail")
                for f in p["folds"]:
                    # the volatility sizing reads its fold from the end of the class name
                    c = f"{gl}_{f['fold_id']}" if book in MXB else f"{f['strategy_class']}_GL"
                    f.update(strategy_class=c, arm_tag=f"{r}_{f['fold_id']}", status="planned")
                    if "model_dir" in f:
                        f["model_dir"] = f"{f['model_dir']}_GL"
                Y._write(r, p)
    print("built", len(only) * len(PERIODS) * len(SEEDS), "plans;", len(made), "_GL classes")
    return 0


def keys(only: list) -> int:
    bad = []
    for book in only:
        src = BOOKS[book][1]
        for period in PERIODS:
            for s in SEEDS:
                ref = src[period][s]
                for f in Y._plan(rid(book, period, s))["folds"]:
                    a, b = GT._key(rid(book, period, s), f["fold_id"], s), GT._key(ref, f["fold_id"], s)
                    if a != b:
                        bad.append((rid(book, period, s), f["fold_id"], a, b))
    print("model keys differing:", bad or "none")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit({"build": build, "keys": keys}[sys.argv[1]](sys.argv[2:] or list(BOOKS)))
