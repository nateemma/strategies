# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""057 M2: tgt_raw16 with the f08 per-fold main scaler (research/model_check/build_scaler.py; GENERATED)."""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

from NNP_TGT_RAW16 import NNP_TGT_RAW16  # noqa: E402


class NNP_TGT_RAW16_FS08(NNP_TGT_RAW16):
    main_scaler_name = "main_scaler_fs_f08"
