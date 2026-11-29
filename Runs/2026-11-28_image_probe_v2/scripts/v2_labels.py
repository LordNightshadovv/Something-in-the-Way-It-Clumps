#!/usr/bin/env python3
"""The label-version switch of image probe v2 (round 3), its receipts and the fail-closed checks.  numpy-free (also imported on pt10).

``label_version`` is ONE key of ``configs/rerun_config.json`` (values ``"v3.2"``, the default of round 3, and ``"v3.1"``, kept to
compare with round 2 and to reproduce it).  ``resolve_label_version`` is the only place that reads it; a command-line
``--label-version`` of the stage scripts overrides it explicitly, and a config without the key is an error (no silent default).

What the version selects: where the presence labels come from.

  v3.2  ``Runs/2026-11-29_image_catalogue_inputs_v3_2/outputs/catalogue_inputs/{A,B}/y_{part}_buffer_{b}arcmin.csv``
  v3.1  ``Runs/2026-11-27_image_cutouts_v2/outputs/catalogue_inputs/{A,B}/y_{part}_buffer_{b}arcmin.csv``      (round 2)

Everything else (arrays, manifest, splits, normalisation constants, ``ids_*`` files: byte-identical in both runs) stays in
``Runs/2026-11-27_image_cutouts_v2``.  ``model_input_v2.load_inputs(task="presence")`` is never used for labels: it reads the v3.1
files and cannot be repointed.

Fail closed, three places (every failure raises ``LabelReceiptError``; nothing falls back to another version):
  1. ``LabelSource.verify_y_file``  SHA-256 of every label file read by ``v2_data.load_labels`` against the receipt, and the number of
     presence-eligible clumps of the file against the receipt (v3.2 sample B, buffer 0, train: 10,863; v3.1: 10,835);
  2. ``verify_export_pair``         the export's ``{S}_labels.csv`` (the file every later stage reads) against the export manifest
     (version recorded when it was built) and against the pinned hash of that version: works on pt10, where the repository does not exist;
  3. the fits and the aggregation carry the version (``fit json['label_version']``) and refuse another one.

The receipts are literals copied from the ``assembly_summary.json`` files of the two label runs (``tests/test_label_version.py``
checks them against those files).  No file of the held-out partition is named here.

The same module resolves the second switch of the config, ``primary_variant`` (2026-11-29; ``resolve_primary_variant``): which of the
background variants ``v1`` / ``allsub`` / ``nosub`` is the PRIMARY treatment of the run (the user chose ``allsub``); the others stay as
comparison variants.  It changes no fit, no feature file and no configuration: the aggregation marks and orients by it, and the fits,
the saved heads, the aggregate summary and ``provenance.json`` record it.  Fail closed like the label version: a config without the key,
a value that is not a variant, or a variant that a tier with variants does not list is an error (``PrimaryVariantError``).
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
RUN = HERE.parent
CONFIG_PATH = RUN / "configs" / "rerun_config.json"
VERSIONS = ("v3.2", "v3.1")
SYNTHETIC = "synthetic"          # unit tests of the pipeline on synthetic data only (unpinned); never a value of the config
PARTS = ("train", "validation")
KNOWN_VARIANTS = ("v1", "allsub", "nosub")     # background variants; equal to v2_lib.VARIANTS and v2_norm.VARIANT_ORDER (a test pins it)
VARIANT_KEYS = ("variants", "control_variants")   # the tier keys that list variants


class LabelReceiptError(RuntimeError):
    """The label files in use do not match the receipt of the requested label version (fail closed)."""


class PrimaryVariantError(RuntimeError):
    """The ``primary_variant`` of the config is missing, not a known variant, or not listed by every tier with variants (fail closed)."""


# (sample, buffer) -> {part: sha256}; presence-eligible clumps per (sample, buffer, part) (README of the v3.2 catalogue-input run)
RECEIPTS: Dict[str, dict] = {
    "v3.2": {
        "label": "presence policy v3.2 (Runs/2026-11-29_image_catalogue_inputs_v3_2)",
        "root_rel": "Runs/2026-11-29_image_catalogue_inputs_v3_2/outputs/catalogue_inputs",
        "assembly_summary_sha256": {"A": "f64d745e3b86d4840768a02e978a8d9f2383e3094d2e45465f6afd70db9b1bed",
                                    "B": "3f4352f9afe09464bd79b505599e78bd0caf0dbadc14ac0d4131585166b02c4c"},
        "y_sha256": {
            ("A", 0): {"train": "16a17976aa2c5e8fa990a8a6b8822a8bd1fe06d3afa2cbf4ccd7eb28b2d55705", "validation": "db0f75f6d43311de21a60f698621fbcec7054e5c2647a35bf60d39d2f660268f"},
            ("A", 1): {"train": "b55fad2cfe647c69c6d37f87a187205f5b061d41e541158d82d79a457539e700", "validation": "db0f75f6d43311de21a60f698621fbcec7054e5c2647a35bf60d39d2f660268f"},
            ("A", 5): {"train": "e0fe5a3657a9f55410ec0c31d4aec93d28ad5e6c63e2335ea43e4899482db40f", "validation": "db0f75f6d43311de21a60f698621fbcec7054e5c2647a35bf60d39d2f660268f"},
            ("B", 0): {"train": "64f9eff33a1b3f4ccd1091bc4475f115f27e44e3b923b3873ef7331ed60dc06d", "validation": "7b75458818b81a929133e804829925dd6415cada41595a59ca1925847de3ed4c"},
            ("B", 1): {"train": "d437d2a907baf5867c568e464a613421be2e10523e5e163135f1d28f0f92a888", "validation": "7b75458818b81a929133e804829925dd6415cada41595a59ca1925847de3ed4c"},
            ("B", 5): {"train": "b9fd3a4281ffb36342a4b00b151316ac933bdb47372e89bccee3fadd323db4ac", "validation": "7b75458818b81a929133e804829925dd6415cada41595a59ca1925847de3ed4c"},
        },
        "presence_eligible": {
            ("A", 0, "train"): 10815, ("A", 1, "train"): 10799, ("A", 5, "train"): 10746,
            ("B", 0, "train"): 10863, ("B", 1, "train"): 10847, ("B", 5, "train"): 10794,
            ("A", 0, "validation"): 2728, ("A", 1, "validation"): 2728, ("A", 5, "validation"): 2728,
            ("B", 0, "validation"): 2759, ("B", 1, "validation"): 2759, ("B", 5, "validation"): 2759,
        },
        # SHA-256 of the export's {S}_labels.csv per "S:buffer" (build_export_v2, train and validation rows only)
        "export_labels_sha256": {
            "B:0": "aac2aec4ae578f030e8c55898de0a3fa449d825363586f81ea02932b6ded78f3",
            "A:0": "d5aca0f1e806ce3091eec07fc0c9aed54273797fa003134f8dea5ad8b8748593",
            "B:1": "98400e24b23afa315a5a9af7aa581a75f69586cf52ddb4ad0ba8db4df5d8bba5",
            "B:5": "4c17ec0b9dc7f60a523344171132e33152e5bc456cd8ece5b7a32934704e2b4b",
        },
    },
    "v3.1": {
        "label": "presence policy v3.1 (Runs/2026-11-27_image_cutouts_v2; round 2)",
        "root_rel": "Runs/2026-11-27_image_cutouts_v2/outputs/catalogue_inputs",
        "assembly_summary_sha256": {"A": "c852c8666def6bc2b043db3b391eab883e82c7a4ef2ed938aa7646633952fc8e",
                                    "B": "212cb4af2b051d5a36e428f4269a718821c93b3fc6d34d56dc3eb28975122d20"},
        "y_sha256": {
            ("A", 0): {"train": "7ba399b6f12fc178ff6fd33215729e86c43920df0107632769bfd3d43690f211", "validation": "ba984e026d83b0cc0e68fd0fb7bed8af3fb4c308ecc59a4f1d7778d34b80f27a"},
            ("A", 1): {"train": "87e0a176f7ed8d6c10d7e01711a1d6e70cbe17ed31d54d15f946bb901612a6ee", "validation": "ba984e026d83b0cc0e68fd0fb7bed8af3fb4c308ecc59a4f1d7778d34b80f27a"},
            ("A", 5): {"train": "ee493bfc090e5639f8b18fb2f5f34fdf44618e1247c9eaf113f3d35232d2b9b1", "validation": "ba984e026d83b0cc0e68fd0fb7bed8af3fb4c308ecc59a4f1d7778d34b80f27a"},
            ("B", 0): {"train": "69c2ec72429f5eaf619de05fd8c64fb2c51cd183ded95b69cd946408538d50c5", "validation": "12aa4247145596762cea68e615965fc65b397c21fa3448a650bf1839b6750dff"},
            ("B", 1): {"train": "86a860d7a7860da3af28507af4cce176b5717b28fe3e5bb6480b20905ad8403c", "validation": "12aa4247145596762cea68e615965fc65b397c21fa3448a650bf1839b6750dff"},
            ("B", 5): {"train": "8410c760c2bd6efed90fe25cdbbcfe489f6211a4965cf3e5a6939cd17f48f9a1", "validation": "12aa4247145596762cea68e615965fc65b397c21fa3448a650bf1839b6750dff"},
        },
        "presence_eligible": {
            ("A", 0, "train"): 10787, ("A", 1, "train"): 10771, ("A", 5, "train"): 10718,
            ("B", 0, "train"): 10835, ("B", 1, "train"): 10819, ("B", 5, "train"): 10766,
            ("A", 0, "validation"): 2723, ("A", 1, "validation"): 2723, ("A", 5, "validation"): 2723,
            ("B", 0, "validation"): 2754, ("B", 1, "validation"): 2754, ("B", 5, "validation"): 2754,
        },
        "export_labels_sha256": {
            "A:0": "674e2da8d9c6804b788431db39e065ec2e6f7b31b04253e2e41c25f8f7c8a388",
            "B:0": "700a933cece95ebee46f1ae9477823baf352518fb9a7116acadaba3bea220120",
            "B:1": "f773a0995baa4ec17739e91c2a392784695cf08e2686ae18a7649dbf9a3cbe0d",
            "B:5": "0cb86939c843696fbab5e58e074cf61f2f75f417d033c47245b56dfd12b73462",
        },
    },
}


def sha256_file(path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


# ---- resolution: the single place -----------------------------------------------------------------------------------------------
def resolve_label_version(cfg: Optional[dict] = None, explicit: Optional[str] = None, config_path: Optional[Path] = None) -> str:
    """``explicit`` (a command-line flag) if given, else the ``label_version`` key of the config; a config without the key is an error."""
    if explicit is not None:
        v = explicit
    else:
        if cfg is None:
            cfg = json.loads(Path(config_path or CONFIG_PATH).read_text())
        if "label_version" not in cfg:
            raise LabelReceiptError("the config has no 'label_version' key (v3.2 or v3.1): there is no silent default")
        v = cfg["label_version"]
    if v not in VERSIONS:
        raise LabelReceiptError(f"label_version must be one of {VERSIONS}, got {v!r}")
    return v


def check_primary_variant(v) -> str:
    """``v`` must be one of ``KNOWN_VARIANTS`` (no tier check: see ``resolve_primary_variant`` for the config)."""
    if not isinstance(v, str) or v not in KNOWN_VARIANTS:
        raise PrimaryVariantError(f"primary_variant must be one of {KNOWN_VARIANTS}, got {v!r}")
    return v


def resolve_primary_variant(cfg: Optional[dict] = None, config_path: Optional[Path] = None) -> str:
    """The ``primary_variant`` key of the config: the only place that reads it.  Fail closed (``PrimaryVariantError``): the key must
    exist (no silent default), name one of ``KNOWN_VARIANTS``, and be listed by every tier that lists variants (``variants`` and
    ``control_variants``), so that the primary variant has a counterpart in every comparison of every tier; at least one tier must list it."""
    if cfg is None:
        cfg = json.loads(Path(config_path or CONFIG_PATH).read_text())
    if "primary_variant" not in cfg:
        raise PrimaryVariantError("the config has no 'primary_variant' key (v1, allsub or nosub): there is no silent default")
    v = check_primary_variant(cfg["primary_variant"])
    n_listing, missing = 0, []
    for name, tier in (cfg.get("tiers") or {}).items():
        for key in VARIANT_KEYS:
            listed = tier.get(key)
            if listed:
                n_listing += 1
                if v not in listed:
                    missing.append(f"{name}.{key}={list(listed)}")
    if missing:
        raise PrimaryVariantError(f"primary_variant {v!r} is not listed by every tier that has variants: {'; '.join(missing)}")
    if n_listing == 0:
        raise PrimaryVariantError(f"primary_variant {v!r}: no tier of the config lists any variant")
    return v


def comparison_variants(primary: str) -> Tuple[str, ...]:
    """The variants other than the primary one, in ``KNOWN_VARIANTS`` order (they stay in the run as comparisons)."""
    check_primary_variant(primary)
    return tuple(x for x in KNOWN_VARIANTS if x != primary)


def norm_comparisons(primary: str) -> List[Tuple[str, str, str]]:
    """The background-variant comparisons as ``(variant of the row, reference variant, comparison name)``, in table order: the primary
    variant minus each comparison variant first (``norm_allsub_minus_v1``, ``norm_allsub_minus_nosub`` for ``allsub``), then the
    differences among the comparison variants, later variant minus earlier one (``norm_nosub_minus_v1``).  The diff of a row is always
    the first variant minus the second: negative = lower error / loss for the first."""
    others = comparison_variants(primary)
    out = [(primary, o, f"norm_{primary}_minus_{o}") for o in others]
    out += [(b, a, f"norm_{b}_minus_{a}") for i, a in enumerate(others) for b in others[i + 1:]]
    return out


# ---- the label source of the Mac-side data layer --------------------------------------------------------------------------------
@dataclass(frozen=True)
class LabelSource:
    version: str
    root: Optional[Path] = None            # None: the repository location of the version (UP.ROOT / receipt root_rel)
    pinned: bool = True                    # False only for the synthetic dataset of the unit tests

    @classmethod
    def for_version(cls, version: str, repo_root: Optional[Path] = None) -> "LabelSource":
        if version not in VERSIONS:
            raise LabelReceiptError(f"label_version must be one of {VERSIONS}, got {version!r}")
        base = Path(repo_root) if repo_root is not None else Path(os.environ.get("ASTRO_ROOT", str(RUN.parents[1])))
        return cls(version, base / RECEIPTS[version]["root_rel"], True)

    @classmethod
    def from_config(cls, cfg: Optional[dict] = None, explicit: Optional[str] = None) -> "LabelSource":
        return cls.for_version(resolve_label_version(cfg, explicit))

    @classmethod
    def synthetic(cls, run_dir: Path) -> "LabelSource":
        """Unit tests on the synthetic dataset run only: labels beside the synthetic ids files, nothing pinned."""
        return cls(SYNTHETIC, Path(run_dir) / "outputs" / "catalogue_inputs", False)

    def y_path(self, sample: str, buffer: int, part: str) -> Path:
        if part not in PARTS:
            raise LabelReceiptError(f"partition {part!r} is not available to this run")
        return Path(self.root) / sample / f"y_{part}_buffer_{int(buffer)}arcmin.csv"

    def expected_sha256(self, sample: str, buffer: int, part: str) -> Optional[str]:
        return RECEIPTS[self.version]["y_sha256"][(sample, int(buffer))][part] if self.pinned else None

    def verify_y_file(self, sample: str, buffer: int, part: str) -> str:
        """Check the label file against the receipt before it is read.  Returns its SHA-256."""
        p = self.y_path(sample, buffer, part)
        got = sha256_file(p)
        want = self.expected_sha256(sample, buffer, part)
        if want is not None and got != want:
            raise LabelReceiptError(f"label_version {self.version}: {p} has sha256 {got}, the receipt says {want}")
        return got

    def verify_counts(self, sample: str, buffer: int, part: str, n_presence_eligible: int) -> None:
        """Presence-eligible clumps of the file against the receipt (v3.2 B, buffer 0, train 10,863; v3.1 10,835)."""
        if not self.pinned:
            return
        want = RECEIPTS[self.version]["presence_eligible"][(sample, int(buffer), part)]
        if int(n_presence_eligible) != want:
            raise LabelReceiptError(f"label_version {self.version}: {sample} buffer {buffer} {part} has {n_presence_eligible} "
                                    f"presence-eligible clumps, the receipt says {want}")

    def describe(self) -> dict:
        """What the outputs record about their labels."""
        if not self.pinned:
            return {"label_version": self.version, "pinned": False}
        r = RECEIPTS[self.version]
        return {"label_version": self.version, "label": r["label"], "label_root": r["root_rel"],
                "assembly_summary_sha256": dict(r["assembly_summary_sha256"]),
                "y_sha256": {f"{s}:{b}": dict(v) for (s, b), v in sorted(r["y_sha256"].items())}}


# ---- the export (what pt10 and the aggregation read) ------------------------------------------------------------------------------
def export_pair_key(sample: str, buffer: int) -> str:
    return f"{sample}:{int(buffer)}"


def verify_export_pair(export_dir, sample: str, buffer: int, version: str) -> str:
    """The export's ``b{buffer}/{sample}_labels.csv`` must be the labels of ``version``: its SHA-256 equals the one in the export
    manifest, the manifest says it was built with ``version``, and (for the two real versions) the hash equals the pin.
    Needs nothing but the export directory, so it runs on pt10.  Returns the SHA-256."""
    d = Path(export_dir)
    man_path = d / "export_manifest.json"
    if not man_path.exists():
        raise LabelReceiptError(f"{d}: no export_manifest.json; rebuild the export with build_export_v2.py (label_version {version})")
    man = json.loads(man_path.read_text())
    if man.get("label_version") != version:
        raise LabelReceiptError(f"{d}: the export was built with label_version {man.get('label_version')!r}, this run wants {version!r}")
    rel = f"b{int(buffer)}/{sample}_labels.csv"
    p = d / rel
    got = sha256_file(p)
    listed = man.get("files_written", {}).get(rel, {}).get("sha256")
    if listed != got:
        raise LabelReceiptError(f"{p}: sha256 {got} differs from the export manifest ({listed})")
    if version in RECEIPTS:
        pin = RECEIPTS[version]["export_labels_sha256"].get(export_pair_key(sample, buffer))
        if pin is None:
            raise LabelReceiptError(f"label_version {version}: no pinned hash for the export labels of {export_pair_key(sample, buffer)}")
        if got != pin:
            raise LabelReceiptError(f"{p}: sha256 {got} differs from the receipt of label_version {version} ({pin})")
    return got


def check_version_matches(recorded: Optional[str], wanted: str, what: str) -> None:
    if recorded != wanted:
        raise LabelReceiptError(f"{what} was produced with label_version {recorded!r}, this run wants {wanted!r}")
