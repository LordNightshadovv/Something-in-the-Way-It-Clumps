"""Fast fixed-width IPAC reader using numpy memmap (all data lines must have identical byte width).
Column spans are taken from the header bar positions (independent re-implementation of the same idea
as ipac_layout, but verified separately against astropy in t4e)."""
import sys; sys.dont_write_bytecode=True
import numpy as np

def header_info(path):
    """Return (names, spans, data_start_byte, line_width_incl_newline). spans are (start,end) byte slices of each field."""
    offset = 0
    header_line = None
    with open(path, "rb") as h:
        while True:
            line = h.readline()
            if not line: raise ValueError("no data")
            if line.startswith(b"|"):
                header_line = line.rstrip(b"\r\n")
                offset += len(line)
                for _ in range(3):  # type, unit, null rows
                    offset += len(h.readline())
                break
            offset += len(line)
        first = h.readline()
    W = len(first)  # includes trailing newline
    bars = [i for i, c in enumerate(header_line) if c == ord("|")]
    names = [header_line[bars[i]+1:bars[i+1]].decode().strip() for i in range(len(bars)-1)]
    spans = [(bars[i]+1, bars[i+1]) for i in range(len(bars)-1)]
    return names, spans, offset, W

def iter_columns(path, cols, chunk_rows=200_000, max_rows=None, start_row=0):
    names, spans, offset, W = header_info(path)
    import os
    size = os.path.getsize(path)
    assert (size - offset) % W == 0, f"file body not a whole number of equal-width lines: {(size-offset)%W}"
    nrows = (size - offset) // W
    mm = np.memmap(path, dtype=np.uint8, mode="r", offset=offset, shape=(nrows, W))
    assert (mm[:, W-1] == 10).all(), "not all lines terminate at expected width"
    end = nrows if max_rows is None else min(nrows, start_row + max_rows)
    for s in range(start_row, end, chunk_rows):
        e = min(end, s + chunk_rows)
        blk = mm[s:e]
        out = {}
        for c in cols:
            a, b = spans[names.index(c)]
            raw = np.ascontiguousarray(blk[:, a:b]).view(f"S{b-a}").ravel()
            out[c] = raw
        yield s, out
    del mm

def to_float(raw):
    s = np.char.strip(raw)
    isnull = (s == b"null") | (s == b"")
    s2 = np.where(isnull, b"nan", s)
    return s2.astype("S32").astype(float)

def to_int(raw):
    return np.char.strip(raw).astype("S32").astype(np.int64)

def to_str(raw):
    return np.char.strip(raw).astype(str)
