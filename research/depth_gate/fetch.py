"""053: fetch Binance UM daily bookDepth archives (2023-01-01..2026-09-07; 10 alts + BTC), checksummed.

    PYTHONPATH=.:evaluation ../../.venv/bin/python -m research.depth_gate.fetch

Downloads are untrusted data: stored as fetched (zip) and parsed later with zipfile / csv; nothing is executed.
Only the module's own https URL pattern is fetched. Resumable: verified / absent entries in manifest_053.json skip.
"""
from __future__ import annotations

import concurrent.futures as cf
import sys
from datetime import timedelta

from research.depth_gate import common as C
from research.new_inputs import fetch as F035


def urls(sym: str) -> list[str]:
    n = (C.LAST_DAY - C.FIRST_DAY).days + 1
    return [f"{F035.DV}/futures/um/daily/bookDepth/{sym}/{sym}-bookDepth-{C.FIRST_DAY + timedelta(d):%Y-%m-%d}.zip"
            for d in range(n)]


def main() -> int:
    if C.busy():
        print("REFUSED: a freqtrade job is running:", C.busy())
        return 2
    man = F035.load_manifest(C.MANIFEST)
    for sym in C.SYMS:
        jobs = []
        for u in urls(sym):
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
