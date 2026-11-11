"""053: fetch Binance UM daily bookDepth archives (2023-01-01..2026-09-07; 10 alts + BTC), checksummed.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.depth_gate.fetch [--extend]

--extend fetches EXT_FIRST..EXT_LAST (2026-09-08..11-10), the overlap with the binance.us record.

Downloads are untrusted data: stored as fetched (zip) and parsed later with zipfile / csv; nothing is executed.
Only the module's own https URL pattern is fetched. Resumable: verified / absent entries in manifest_053.json skip.
"""
from __future__ import annotations

import concurrent.futures as cf
import sys
from datetime import timedelta

from research.depth_gate import common as C
from research.new_inputs import fetch as F035


def urls(sym: str, first=C.FIRST_DAY, last=C.LAST_DAY) -> list[str]:
    n = (last - first).days + 1
    return [f"{F035.DV}/futures/um/daily/bookDepth/{sym}/{sym}-bookDepth-{first + timedelta(d):%Y-%m-%d}.zip"
            for d in range(n)]


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    rng = (C.EXT_FIRST, C.EXT_LAST) if "--extend" in argv else (C.FIRST_DAY, C.LAST_DAY)
    if C.busy():
        print("REFUSED: a freqtrade job is running:", C.busy())
        return 2
    man = F035.load_manifest(C.MANIFEST)
    for sym in C.SYMS:
        jobs = []
        for u in urls(sym, *rng):
            dest = C.BOOK / sym / u.rsplit("/", 1)[1]
            e = man.get(str(dest))
            if e and (e["status"] == "absent" or (e["status"] == "verified" and dest.is_file())):
                continue
            jobs.append((u, dest))
        counts: dict = {}
        with cf.ThreadPoolExecutor(max_workers=8) as ex:
            futs = {ex.submit(F035.fetch_one, u, d): d for u, d in jobs}
            for fu in cf.as_completed(futs):
                e = fu.result()
                man[str(futs[fu])] = e
                counts[e["status"]] = counts.get(e["status"], 0) + 1
        F035.save_manifest(man, C.MANIFEST)
        print(sym, len(jobs), counts, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
