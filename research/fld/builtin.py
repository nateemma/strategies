"""059 built-in registrations: the input sets of the study (research R4) and the grid's label kinds."""
from __future__ import annotations

from research.fld import labels  # noqa: F401  (registers the label kinds)
from research.fld.registry import INPUT_SETS, register_input_set

if "aro24" not in INPUT_SETS:
    register_input_set("aro24", provider="aro24", note="ARO's 24 indicators (NNNC_A_Raw_Open frame)")
    register_input_set("raw8", provider="raw8", note="GBR's 8 raw price features (NNNC_ForwardMAE_Raw frame)")
    register_input_set("raw8_xa", provider="raw8_xa", note="raw8 + mt2dxa's 26 cross-asset columns")
