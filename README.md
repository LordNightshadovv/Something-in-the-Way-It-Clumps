# Something in the Way It Clumps

Private research workspace snapshot for Astro x AI, saved 2026-11-01.

The included backup contains survey catalogues, cross-matching and YSO classification scripts, policies, run outputs, reviews, and explanatory figures. This backup preserves existing work; it does not certify scientific validity or mark a final paper release.

## Contents

- `Maps & Catalog/`: catalogue inputs, preprocessing scripts and outputs.
- `Runs/`: recorded pipeline runs and their documentation.
- [Models](Models/README.md): trained and frozen model weights by round, a registry with SHA-256 hashes (`Models/registry.csv`), and `Models/tools/build_registry.py` to rebuild and verify it. `Model Backups/` is now only a compatibility symlink.
- `Policies/`: matching and classification choices.
- `Reviews/`: reviews with their existing authorship and provenance.
- [Explainer Notes & Visuals](<Explainer Notes & Visuals/README.md>): learning notes and scientific diagrams, including the YSO foundations syllabus and galactic sky explorer.
- [Research planning](docs/planning/): the multimodal AI track plan. Proposals and other planning documents stay local and private.
- `Paper/`: research writing and [citation styles](Paper/citation-styles/aas-current-custom/README.md).

## Research backup restoration

Included files above 5 MiB are stored in the private GitHub release `workspace-backup-2026-11-01`, in split gzip-compressed tar archives. Smaller files are tracked in Git. The manifest in `backup/manifest.json` records paths, sizes, SHA-256 hashes and storage locations. Existing scientific files were copied without rewriting their contents.

The release holds four asset sets: `clean-2026-11-06` (the original large files), `2026-11-26` (large run, model-backup and review-evidence files added in the November research updates), `2026-11-29` (the three large random-forest files at their new `Models/` paths; uploaded and verified on 2026-11-29) and `2026-11-29b` (the 33 presence random forests above 5 MiB that the round-2 save-run and the round-3 catalogue run saved: 3 under `Models/round2_shared_clumps_2026-11-27/catalogue/` and 30 under `Models/round3_post_antigravity/catalogue/`; one part of 143,799,371 bytes holding 775,994,681 bytes of files; **upload pending**, so it cannot be downloaded until it is uploaded and recorded in `backup/upload-verification.json`). All four are needed for a full restoration. From the root of a fresh clone, with authenticated GitHub CLI:

```sh
mkdir -p /tmp/astro-release-download
gh release download workspace-backup-2026-11-01 --repo LordNightshadovv/Something-in-the-Way-It-Clumps --dir /tmp/astro-release-download
(cd /tmp/astro-release-download && shasum -a 256 -c SHA256SUMS-clean-2026-11-06)
(cd /tmp/astro-release-download && shasum -a 256 -c SHA256SUMS-2026-11-26)
(cd /tmp/astro-release-download && shasum -a 256 -c SHA256SUMS-2026-11-29)
(cd /tmp/astro-release-download && shasum -a 256 -c SHA256SUMS-2026-11-29b)   # upload pending: fails until the set is uploaded
cat /tmp/astro-release-download/workspace-large-files-clean-2026-11-06.tar.gz.part* | tar -xz -f -
cat /tmp/astro-release-download/workspace-large-files-2026-11-26.tar.gz.part* | tar -xz --exclude 'Model Backups/*' -f -
cat /tmp/astro-release-download/workspace-large-files-2026-11-29.tar.gz.part* | tar -xz -f -
cat /tmp/astro-release-download/workspace-large-files-2026-11-29b.tar.gz.part* | tar -xz -f -   # upload pending
python3 backup/verify_snapshot.py
```

Until the `2026-11-29b` set is uploaded, leave out its two lines (`shasum` and `tar`); `backup/verify_snapshot.py` will then report the 33 forests as missing. The set extracts only regular files under `Models/round2_shared_clumps_2026-11-27/catalogue/` and `Models/round3_post_antigravity/catalogue/`, and does not touch the `Model Backups` symlink, so it needs no `--exclude`.

Order and the `--exclude 'Model Backups/*'` flag matter. Since 2026-11-29 `Model Backups/2026-11-21_week9_pretest_v1` is a relative symlink into `Models/round1_original_cellD_2026-11-21/frozen_snapshot`, and the `2026-11-26` archive still holds three random-forest files at the old `Model Backups/...` paths. The default macOS `tar` (bsdtar 3.5.3) refuses to extract through a symlink: those three entries fail with "Cannot extract through symlink" and tar exits with status 1 (all other entries are still extracted). The flag skips them; the `2026-11-29` set restores the same bytes at the new paths, and the old paths resolve through the symlink. Tested on 2026-11-29 in a scratch tree: with the flag both sets extract with exit status 0 and the three files match their originals. The `2026-11-26` archive's other `Runs/` copies of those three files are unaffected. `tar -xzP` would write through the symlink instead, but it also disables bsdtar's other path protections, so the exclusion is preferred. The `--exclude` flag is also accepted by GNU tar (not tested here).

GitHub's automatically generated source ZIP alone does **not** contain the large files. Download the release assets as well. Keep the repository private: it contains research working material.

Transient OS metadata, Python/pytest caches and office lock files are excluded. Their exclusions are documented in the manifest. The archive is a development backup, not a DOI-bearing publication deposit. Future work requires new commits and, for changed large files, new release assets/manifests. Private local documents are excluded from this backup.

Backup preparation: Codex, 2026-11-01. Original authorship of research files remains as recorded in those files and `Reviews/AUTHORSHIP.md`.

Backup refreshed 2026-11-26 by Claude Code (Sonnet subagent); raw Hi-GAL/DS9 maps and the 17,596 spatial cutouts are not in the backup.

`Models/` and the `2026-11-29` asset set were added 2026-11-29 by Claude Code (Sonnet subagent) for the primary assistant. The frozen week-9 snapshot was moved there with its contents byte-unchanged; `backup/manifest.json` keeps its old `Model Backups/` entries (they verify through the symlink) and adds entries for the new paths. The `2026-11-29` upload is recorded in `backup/upload-verification.json`.

The `2026-11-29b` set and the manifest entries for the saved round-2 and round-3 models (`Models/round2_shared_clumps_2026-11-27/`, `Models/round3_post_antigravity/catalogue/`, `.../image_probe_v2/`, `.../image_probe_v2_shared_train/`: 1,886 paths, 33 in the release set and 1,853 in Git) were prepared on 2026-11-30 by Claude Code (Sonnet subagent) for the primary assistant, from files hash-checked against `Models/round2_shared_clumps_2026-11-27/FROZEN.json` and `Runs/2026-11-28_tabular_fair_comparison_v1/FROZEN_round3.json`. The set is built and tested (extracted into an empty directory and compared byte for byte) but **not yet uploaded**; its receipt will be added to `backup/upload-verification.json` after the upload.

Two existing review directory symlinks retain their original absolute targets. On another computer, these links may need relinking to the corresponding directories within the restored workspace; the target directories themselves are included.

Backup records: `backup/manifest.json` rows for release files carry a `release_asset_set` field; `backup/release-assets.json` lists the split parts of every asset set; `backup/upload-verification.json` keeps the original 2026-11-06 receipt at the top level and records later uploads in its `later_uploads` list. The manifest does not list `README.md` or `backup/` files themselves.
