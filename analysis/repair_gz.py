"""Salvage multi-member gzip JSONL files that contain truncated/corrupt members.

A killed writer can leave a truncated gzip member mid-file; members appended
afterwards (by a resumed run) are fine but unreachable by normal readers.
This scans for gzip magic bytes, decompresses each member independently
(keeping partial output from damaged ones), keeps whole JSON lines, and
atomically rewrites the file as a single clean gzip member.
"""

import gzip
import json
import sys
import zlib
from pathlib import Path

MAGIC = b"\x1f\x8b\x08"
CHUNK = 1 << 16


def decompress_member(raw: bytes, start: int):
    """Return (output_bytes, next_scan_pos, ok)."""
    d = zlib.decompressobj(wbits=31)
    out, pos = bytearray(), start
    while pos < len(raw):
        chunk = raw[pos : pos + CHUNK]
        try:
            out += d.decompress(chunk)
        except zlib.error:
            return bytes(out), start + len(MAGIC), False
        pos += len(chunk)
        if d.eof:
            consumed = pos - start - len(d.unused_data)
            return bytes(out), start + max(consumed, 1), True
    # ran out of bytes without reaching end-of-member: truncated
    return bytes(out), len(raw), False


def salvage(path: Path) -> None:
    raw = path.read_bytes()
    lines, pos, ok_n, bad_n = [], 0, 0, 0
    while True:
        start = raw.find(MAGIC, pos)
        if start < 0:
            break
        out, pos, ok = decompress_member(raw, start)
        ok_n += ok
        bad_n += not ok
        for ln in out.split(b"\n"):
            if not ln.strip():
                continue
            try:
                json.loads(ln)
                lines.append(ln)
            except (json.JSONDecodeError, UnicodeDecodeError):
                pass
    tmp = path.with_suffix(".tmp.gz")
    with gzip.open(tmp, "wb", compresslevel=6) as f:
        for ln in lines:
            f.write(ln + b"\n")
    tmp.replace(path)
    print(f"{path.name}: {ok_n} ok / {bad_n} damaged members, {len(lines)} lines kept")


if __name__ == "__main__":
    for p in sys.argv[1:]:
        salvage(Path(p))
