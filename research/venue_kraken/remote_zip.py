"""Read members of Kraken's split OHLCVT archive (Kraken_OHLCVT_Full.zip.part00..04, public, assets.kraken.com)
by HTTP range requests, so only the zip directory and the wanted members are downloaded (user 2026-11-22: option B,
delete the file afterwards -- nothing but the extracted members is ever stored). zipfile checks each member's CRC32.

    ../../.venv/bin/python -m research.venue_kraken.remote_zip list | fetch <outdir> <member> ...
"""
from __future__ import annotations

import io
import sys
import urllib.request
import zipfile
from pathlib import Path

BASE = "https://assets.kraken.com/marketing/institutions/Kraken_OHLCVT_Full.zip.part0"
SIZES = [2097152000] * 4 + [1157945626]          # Content-Length of part00..part04 (HEAD, 2026-11-22)


class RangeFile(io.RawIOBase):
    """The five parts as one seekable read-only file; reads become range requests (8 MB read-ahead)."""

    def __init__(self):
        self.pos, self.total, self.got = 0, sum(SIZES), 0
        self._buf_start, self._buf = -1, b""

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = {0: off, 1: self.pos + off, 2: self.total + off}[whence]
        return self.pos

    def _get(self, start, n):
        out, i, base = b"", 0, 0
        while n > 0 and start < self.total:
            while start >= base + SIZES[i]:
                base += SIZES[i]
                i += 1
            lo, hi = start - base, min(start - base + n, SIZES[i]) - 1
            req = urllib.request.Request(f"{BASE}{i}", headers={"Range": f"bytes={lo}-{hi}", "User-Agent": "curl/8.7.1"})
            with urllib.request.urlopen(req, timeout=60) as r:
                b = r.read()
            self.got += len(b)
            out += b
            start += len(b)
            n -= len(b)
        return out

    def readinto(self, b):
        n = len(b)
        if n == 0 or self.pos >= self.total:
            return 0
        if not (self._buf_start <= self.pos and self.pos + n <= self._buf_start + len(self._buf)):
            self._buf_start, self._buf = self.pos, self._get(self.pos, max(n, 8 << 20))
        o = self.pos - self._buf_start
        d = self._buf[o:o + n]
        b[:len(d)] = d
        self.pos += len(d)
        return len(d)


def main(argv) -> int:
    f = RangeFile()
    z = zipfile.ZipFile(io.BufferedReader(f, 1 << 20))
    if argv[0] == "list":
        for i in z.infolist():
            print(i.filename, i.file_size)
    else:
        out = Path(argv[1])
        out.mkdir(parents=True, exist_ok=True)
        for m in argv[2:]:
            (out / Path(m).name).write_bytes(z.read(m))          # CRC32 checked by zipfile
            print(m, z.getinfo(m).file_size)
    print(f"downloaded {f.got / 1e6:.1f} MB of {f.total / 1e9:.2f} GB", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
