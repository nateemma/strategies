"""059 addendum 2: har + cross-asset (preregistration.json addenda[addendum2]).

  har_xa  har's multi-scale representation (NNNC_HAR) + the 26 cross-asset columns raw8_xa adds
          (research/flh/inputs.py xasset_extra), built through flh's input cache and perturbation check.

Its own Holm family (addendum2); compared with har (does cross-asset add?) and raw8_xa (is har the better base?).
Registered at CLI start (research/fld/__main__.py), not in builtin.py, so no other set's cache key changes.
"""
from __future__ import annotations

from research.fld.registry import INPUT_SETS, register_input_set

ADDENDUM2_SETS = ("har_xa",)

if "har_xa" not in INPUT_SETS:
    register_input_set("har_xa", provider="har_xa", note="addendum 2: har + mt2dxa's 26 cross-asset columns")
