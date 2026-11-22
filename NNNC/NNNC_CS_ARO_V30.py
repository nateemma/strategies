"""073 A5a: cs_aro with the ':disagree' entries vetoed at agree share 0.30 (keep the top 30% of width-book candidates by
p_buy), kept entries at the base stake. Model key = NNNC_CS_ARO's (AGREE_SHARE / STAKE_WEIGHTS are not key inputs)."""

import sys
from pathlib import Path


sys.path.append(str(Path(__file__).parent))

from _disagree_veto import DisagreeVetoMixin  # noqa: E402
from NNNC_CS_ARO import NNNC_CS_ARO  # noqa: E402


class NNNC_CS_ARO_V30(DisagreeVetoMixin, NNNC_CS_ARO):
    AGREE_SHARE = 0.30
    STAKE_WEIGHTS = (1.0, 1.0)
