"""Head sizer study: the HGB sizer's instrument checks (research/hgb_sizer/instrument.py) on cs_prof / cs_flmix,
against the arm's score tables. No P&L is read. Writes research/head_sizer/<arm>/instrument.json.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.head_sizer.instrument --arm prof
"""
from __future__ import annotations

import argparse
from pathlib import Path

from research.head_sizer.signals import out_dir
from research.hgb_sizer import instrument as HI


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["prof", "flmix", "nnmt2", "nnmt2a", "nnmt2b", "nnmt2d", "nnmt2e"])
    a = ap.parse_args(argv)
    HI.OUT, HI.HERE = out_dir(a.arm), Path(__file__).resolve().parent / a.arm
    return HI.main()


if __name__ == "__main__":
    raise SystemExit(main())
