# Model Backups: compatibility link

`2026-11-21_week9_pretest_v1` here is a **relative symlink** to `../Models/round1_original_cellD_2026-11-21/frozen_snapshot`. The frozen week-9 snapshot was moved to `Models/` on 2026-11-29 (contents byte-unchanged; `SHA256.json` inside still verifies every entry). The old path is kept so that existing references keep working.

These files still use the old path:

- `Runs/2026-11-27_catalogue_rerun_shared_v1/scripts/cr_common.py`
- `Runs/2026-11-28_tabular_fair_comparison_v1/scripts/tfc_common.py`
- files of `Runs/2026-11-28_security_fixes_v1` (README and `outputs/unsafe_deserialization_scan.json`)
- `backup/manifest.json` (entries under `Model Backups/`; they resolve through the link)

Do not put new files here. See `Models/README.md`.
