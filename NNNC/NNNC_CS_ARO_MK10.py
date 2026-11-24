"""073 A5c (research/venue_kraken/preregistration_phaseA.json c_maker_entry): NNNC_CS_ARO on Kraken candles with new
long entries as a limit at signal-bar close x (1 - 10 bp) (utils/MakerEntryMixin). freqtrade fills on TOUCH; THROUGH and
the marketable-as-taker rule (amendment 1) are applied offline by research/venue_kraken/maker.py. The take-profit is the
space-b locked value, from the plan's params snapshot. Model key = NNNC_CS_ARO's (MakerEntryMixin is key-ignored)."""

import sys
from pathlib import Path


sys.path.append(str(Path(__file__).parent))

from NNNC_CS_ARO_KRK import NNNC_CS_ARO_KRK  # noqa: E402
from utils.MakerEntryMixin import MakerEntryMixin  # noqa: E402


class NNNC_CS_ARO_MK10(MakerEntryMixin, NNNC_CS_ARO_KRK):
    MAKER_ENTRY_BP = 10
