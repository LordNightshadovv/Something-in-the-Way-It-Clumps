#!/usr/bin/env python3
"""The source-validity cache behind the check #19 evidence: build, hash, verify (new file, no frozen counterpart).

Check #19 (``run_check19_trainval.py``, ``run_checks_v2.py``, ``fault_injection_check19.py``) reads one validity cache per source
tile, ``valid_<tile stem>.npz`` (``packed`` = ``np.packbits`` of ``(coverage > 0) & isfinite(image)``, ``shape``, ``meta``,
``signature``).  The evidence was first produced from the builder's cache kept in an earlier session's ``/private/tmp`` scratch
directory, which a reboot or routine clean-up removes.  This module

  * ``build``   copies the 130 ``valid_*.npz`` files into ``outputs/check19_cache/`` of this run (the default ``--cache-dir`` of the three
                scripts), re-hashes every copy against its source and writes ``CACHE_MANIFEST.json`` (SHA-256 and size of every file,
                which of them ``run_check19_trainval`` opens);
  * ``verify``  re-hashes the files of a cache directory against ``CACHE_MANIFEST.json`` (all of them, or only the named tiles);
  * ``verify_cache`` is the function ``run_check19_trainval.py`` calls before it opens a tile cache.

The ``ext8_*.npz`` files that sit next to the validity caches in the original scratch directory are the option-B exterior caches; no
code of this run reads them, so they are neither copied nor hashed (their count and total size are recorded in the manifest).
Only source-map validity is cached: no clump label, feature or partition row is involved.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, Iterable, Optional

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
RUN = HERE.parents[1]                                           # patched/image_cutouts_v2 -> patched -> run
DEFAULT_CACHE_DIR = RUN / "outputs" / "check19_cache"
MANIFEST_NAME = "CACHE_MANIFEST.json"
PREFIX, SUFFIX = "valid_", ".npz"


class CacheMismatch(RuntimeError):
    """A cache file is missing, unlisted or does not match the SHA-256 recorded in the manifest."""


def sha256_file(path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def cache_name(tile_name: str) -> str:
    """``HiGAL_l11.000_250um_image.fits`` -> ``valid_HiGAL_l11.000_250um_image.npz`` (what ``cutout_lib._mask_cache_file`` writes)."""
    return f"{PREFIX}{Path(tile_name).stem}{SUFFIX}"


def load_manifest(cache_dir: Path, manifest_path: Optional[Path] = None) -> dict:
    path = Path(manifest_path) if manifest_path else Path(cache_dir) / MANIFEST_NAME
    if not path.exists():
        raise CacheMismatch(f"no cache manifest at {path}")
    return json.loads(path.read_text())


def verify_cache(cache_dir, names: Optional[Iterable[str]] = None, manifest_path=None) -> Dict[str, str]:
    """Hash ``names`` (default: every file of the manifest) in ``cache_dir`` and compare with the manifest.

    Returns {name: sha256} of the verified files.  Raises ``CacheMismatch`` for a name that is not in the manifest, a file that is
    missing, or a digest that differs (so a stale, truncated or replaced cache can never silently feed the evidence)."""
    cache_dir = Path(cache_dir)
    listed = load_manifest(cache_dir, manifest_path)["files"]
    wanted = sorted(listed) if names is None else sorted(set(names))
    out: Dict[str, str] = {}
    for name in wanted:
        if name not in listed:
            raise CacheMismatch(f"{name} is not listed in the cache manifest")
        path = cache_dir / name
        if not path.is_file():
            raise CacheMismatch(f"{name} is missing from {cache_dir}")
        got = sha256_file(path)
        if got != listed[name]["sha256"]:
            raise CacheMismatch(f"{name}: SHA-256 {got} != manifest {listed[name]['sha256']}")
        if path.stat().st_size != listed[name]["bytes"]:
            raise CacheMismatch(f"{name}: size {path.stat().st_size} != manifest {listed[name]['bytes']}")
        out[name] = got
    return out


def read_verified_bytes(cache_dir, name: str, listed: Optional[dict] = None) -> bytes:
    """Bytes of one cache file, read once.  With ``listed`` (the manifest's ``files`` mapping) the digest and size of exactly these
    bytes are checked before they are returned, so the caller can parse them from memory (no check-then-reopen gap)."""
    data = (Path(cache_dir) / name).read_bytes()
    if listed is not None:
        if name not in listed:
            raise CacheMismatch(f"{name} is not listed in the cache manifest")
        got = hashlib.sha256(data).hexdigest()
        if got != listed[name]["sha256"] or len(data) != listed[name]["bytes"]:
            raise CacheMismatch(f"{name}: SHA-256 {got} / {len(data)} bytes != manifest {listed[name]['sha256']} / {listed[name]['bytes']}")
    return data


def build(source_dir: Path, dest_dir: Path, opened_by_check19: Iterable[str] = (), note: str = "") -> dict:
    """Copy ``valid_*.npz`` from ``source_dir`` into ``dest_dir`` (refusing to overwrite), verify every copy and write the manifest."""
    source_dir, dest_dir = Path(source_dir), Path(dest_dir)
    sources = sorted(p for p in source_dir.glob(f"{PREFIX}*{SUFFIX}") if p.is_file())
    if not sources:
        raise SystemExit(f"no {PREFIX}*{SUFFIX} files in {source_dir}")
    if (dest_dir / MANIFEST_NAME).exists():
        raise SystemExit(f"refusing to overwrite {dest_dir / MANIFEST_NAME}")
    ext = sorted(p for p in source_dir.glob("ext8_*.npz") if p.is_file())
    opened = sorted(set(opened_by_check19))
    dest_dir.mkdir(parents=True, exist_ok=True)
    files = {}
    for src in sources:
        dst = dest_dir / src.name
        if dst.exists():
            raise SystemExit(f"refusing to overwrite {dst}")
        digest = sha256_file(src)
        shutil.copyfile(src, dst)                                   # contents only: no timestamps or modes are part of the evidence
        if sha256_file(dst) != digest:
            raise SystemExit(f"copy of {src.name} differs from its source")
        files[src.name] = {"sha256": digest, "bytes": src.stat().st_size, "opened_by_run_check19_trainval": src.name in opened}
    unknown = sorted(set(opened) - set(files))
    if unknown:
        raise SystemExit(f"opened-by-check19 names not in the source directory: {unknown[:5]}")
    manifest = {
        "what": "source-validity caches (valid_<tile>.npz) read by the check #19 evidence of this run",
        "built": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        "source_directory_at_time_of_use": str(source_dir),
        "note": note,
        "n_files": len(files), "total_bytes": sum(v["bytes"] for v in files.values()),
        "n_opened_by_run_check19_trainval": sum(v["opened_by_run_check19_trainval"] for v in files.values()),
        "ext8_files_in_source_not_copied_and_not_read_by_this_run": {"count": len(ext), "total_bytes": sum(p.stat().st_size for p in ext)},
        "files": files}
    (dest_dir / MANIFEST_NAME).write_text(json.dumps(manifest, indent=1) + "\n")
    return manifest


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="copy valid_*.npz from --source-dir into --dest-dir and write the manifest")
    b.add_argument("--source-dir", type=Path, required=True)
    b.add_argument("--dest-dir", type=Path, default=DEFAULT_CACHE_DIR)
    b.add_argument("--opened-list", type=Path, default=None, help="json list of the cache files run_check19_trainval opened")
    b.add_argument("--note", default="")
    v = sub.add_parser("verify", help="re-hash the files of a cache directory against its manifest")
    v.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    a = ap.parse_args(argv)
    if a.cmd == "build":
        opened = [Path(n).name for n in json.loads(a.opened_list.read_text())] if a.opened_list else []
        m = build(a.source_dir, a.dest_dir, opened, a.note)
        print(f"copied {m['n_files']} files, {m['total_bytes']} bytes; {m['n_opened_by_run_check19_trainval']} opened by run_check19_trainval -> {a.dest_dir}")
    else:
        got = verify_cache(a.cache_dir)
        print(f"verified {len(got)} files against {a.cache_dir / MANIFEST_NAME}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
