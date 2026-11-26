# Something in the Way It Clumps

Private research workspace snapshot for Astro x AI, saved 2026-11-01.

The included backup contains survey catalogues, cross-matching and YSO classification scripts, policies, run outputs, reviews, and explanatory figures. This backup preserves existing work; it does not certify scientific validity or mark a final paper release.

## Contents

- `Maps & Catalog/`: catalogue inputs, preprocessing scripts and outputs.
- `Runs/`: recorded pipeline runs and their documentation.
- `Policies/`: matching and classification choices.
- `Reviews/`: reviews with their existing authorship and provenance.
- [Explainer Notes & Visuals](<Explainer Notes & Visuals/README.md>): learning notes and scientific diagrams, including the YSO foundations syllabus and galactic sky explorer.
- [Research planning](docs/planning/): the multimodal AI track plan. Proposals and other planning documents stay local and private.
- `Paper/`: research writing and [citation styles](Paper/citation-styles/aas-current-custom/README.md).

## Research backup restoration

Included files above 5 MiB are stored in the private GitHub release `workspace-backup-2026-11-01`, in split gzip-compressed tar archives. Smaller files are tracked in Git. The manifest in `backup/manifest.json` records paths, sizes, SHA-256 hashes and storage locations. Existing scientific files were copied without rewriting their contents.

The release holds two asset sets: `clean-2026-11-06` (the original large files) and `2026-11-26` (large run, model-backup and review-evidence files added in the November research updates). Both are needed for a full restoration. From the root of a fresh clone, with authenticated GitHub CLI:

```sh
mkdir -p /tmp/astro-release-download
gh release download workspace-backup-2026-11-01 --repo LordNightshadovv/Something-in-the-Way-It-Clumps --dir /tmp/astro-release-download
(cd /tmp/astro-release-download && shasum -a 256 -c SHA256SUMS-clean-2026-11-06)
(cd /tmp/astro-release-download && shasum -a 256 -c SHA256SUMS-2026-11-26)
cat /tmp/astro-release-download/workspace-large-files-clean-2026-11-06.tar.gz.part* | tar -xz -f -
cat /tmp/astro-release-download/workspace-large-files-2026-11-26.tar.gz.part* | tar -xz -f -
python3 backup/verify_snapshot.py
```

GitHub's automatically generated source ZIP alone does **not** contain the large files. Download the release assets as well. Keep the repository private: it contains research working material.

Transient OS metadata, Python/pytest caches and office lock files are excluded. Their exclusions are documented in the manifest. The archive is a development backup, not a DOI-bearing publication deposit. Future work requires new commits and, for changed large files, new release assets/manifests. Private local documents are excluded from this backup.

Backup preparation: Codex, 2026-11-01. Original authorship of research files remains as recorded in those files and `Reviews/AUTHORSHIP.md`.

Backup refreshed 2026-11-26 by Claude Code (Sonnet subagent); raw Hi-GAL/DS9 maps and the 17,596 spatial cutouts are not in the backup.

Two existing review directory symlinks retain their original absolute targets. On another computer, these links may need relinking to the corresponding directories within the restored workspace; the target directories themselves are included.

Backup records: `backup/manifest.json` rows for release files carry a `release_asset_set` field; `backup/release-assets.json` lists the split parts of both asset sets; `backup/upload-verification.json` keeps the original 2026-11-06 receipt at the top level and records later uploads in its `later_uploads` list. The manifest does not list `README.md` or `backup/` files themselves.
