# UKIDSS GPS DR8 CrossID retrieval for Hi-GAL parent clumps

This folder retrieves **all** UKIDSS GPS DR8 `source` rows within 65 arcsec of
each of the 17,596 accepted Hi-GAL parent clumps. It is a circular retrieval
step. The exact Molinari 350 µm FWHM ellipse cut and YSO classification are
separate later steps. A UKIDSS source can legitimately appear around more than
one overlapping clump; these source–clump pairings are preserved.

## Input and settings

The canonical input is
[`../query_input_batches/parent_clump_query_input_with_batch_id.tbl`](../query_input_batches/parent_clump_query_input_with_batch_id.tbl).
It has numeric `batch_id` values 1–18 and J2000 PMW-centered `ra` and `dec`.
The older `ukidss_batch_XX.tbl` files in `../superseded_query_batch_files/`
are checked for agreement, but the canonical table is the source used to make
the coordinate uploads. No original input files are edited.

WSA settings: `UKIDSSDR8PLUS`, programme ID 102 (`GPS`), base table `source`,
65 arcsec radius, J2000 input coordinates, VOTable output, and all nearby
sources. The output requests WSA's default GPS source fields plus
`mergedClassStat` and the J/H/K_1/K_2 `ErrBits` and `ppErrBits` fields.
Both K bands are retained because GPS has `K_1` and `K_2` columns. WSA's
numeric missing-value sentinels are left as supplied; downstream photometry
work must interpret those sentinels before using the magnitudes.
The request retains Astroquery's `source` table constraint
`(priOrSec<=0 OR priOrSec=frameSetID)`; the all-match setting applies to
all WSA source rows satisfying that constraint within each cone.

## Why the direct HTTP implementation differs from Astroquery

Installed Astroquery 0.4.11 `wfau/core.py` constructs a CrossID POST and then
raises `NotImplementedError`. It sets `nearest=1` for `pairing="all"`, sends
payload fields in URL parameters, and converts the radius to arcminutes.
We first sent that exact structure as a two-clump probe and saved its raw
response. We then compared it with the live WSA CrossID form. The form
specifies multipart **body** fields, radius in **arcseconds**, and
`nearest=0` for **All nearby objects**. A two-clump response with `nearest=1`
returned only two rows; `nearest=0` returned 2,612 rows and multiple sources
per clump. The upload is sent as a multipart file field named `uploadFile`
with the filename `file.txt`, as the live form expects. The scripts use the
observed all-match behavior. Probe
requests and responses are retained under `diagnostics/`.

The coordinate upload is plain text with one `RA Dec` pair per row, in the
same order as the selected batch. WSA returns a 1-based `upload_ID` and
`upload_RA`/`upload_Dec`. Each output `clump_id` is assigned only after
checking all those fields against the local input, then independently checking
WSA's `distance` against an Astropy spherical separation. WSA may return a
placeholder row for an input with no source; a placeholder is counted as a
zero-match clump, never as a pairing.

## Run and resume

Dependencies and the versions used here are in `requirements.txt`. With a
normal working network proxy, omit `--direct`. This
machine's configured proxy was unavailable during the run, so `--direct`
uses a `requests.Session` with `trust_env=False`.

```bash
python3 -B run_phase1.py --direct
python3 -B run_all_batches.py --direct
```

The first command is only needed to reproduce Phase 1; because the validated
`phase1_batch_01/` is preserved, supply `--output-dir NEW_FOLDER` for a new
run. The second command requires the validated `phase1_batch_01/` report,
checks all 18
batch inputs, and runs batches 2–18 sequentially. Reruns skip completed
batches whose FITS table, downloaded VOTable checksum, report, and parent
input checksum still validate. Each new attempt gets its own folder so failed
HTTP bodies and partial downloads remain available for diagnosis. Transient
transport and server errors receive at most three attempts, with a 30-second
delay. Failed batch IDs are written to `failed_batch_ids.json`; other batches
continue.

## Outputs and validation

- `phase1_batch_01/`: saved upload text, request and response diagnostics,
  original compressed VOTable, validated FITS pairings, and report for batch 1.
- `production_batches/batch_NN/attempt_MM/`: the same artifacts for each later
  batch; `completed.json` marks a validated attempt.
- `production_summary.json` and `failed_batch_ids.json`: checkpoint state.
- `ukidss_gps_dr8_all_pairings.parquet`: one combined source–clump pairing
  table written only after every batch validates. It keeps all pairings.
- `full_validation_report.json`: final counts, checksums, file sizes, and
  per-batch readback results. The combined Parquet table is read back with
  Astropy, one batch at a time, to check that it is complete.

The Phase 1 report records 1,000 submitted clumps, 1,166,740 returned
pairings, 1,000 clumps with at least one source, zero without one, and no
duplicate `(clump_id, sourceID)` pair. It verifies all requested J/H/K and
quality columns. These are WSA search returns inside 65 arcsec, not accepted
YSO labels or 350 µm ellipse members.

The completed 18-batch run records 17,596 submitted clumps, 19,918,186
source–clump pairings, 17,565 clumps with at least one source, and 31 with
none. All 31 zero-match clumps occur in batch 15; their IDs are listed in
`full_validation_report.json`. There are 17,877,669 unique UKIDSS `sourceID`
values and zero duplicate `(clump_id, sourceID)` pairs. Repeated source IDs
across overlapping clump cones are retained. The combined Parquet file has
19,918,186 rows and was read back by Astropy for every batch.

For the WSA interface, see the [CrossID notes](http://wsa.roe.ac.uk/crossID_notes.html)
and [CrossID form](http://wsa.roe.ac.uk:8080/wsa/crossID_form.jsp?database=UKIDSSDR8PLUS&programmeID=102&baseTable=source).
