# UKIDSS GPS DR8 Astroquery Phase 1

This folder contains a one-batch Phase 1 runner for the canonical query input
`../query_input_batches/parent_clump_query_input_with_batch_id.tbl`. It filters
numeric `batch_id = 1` and verifies the expected 1,000 rows before preparing a
single WSA CrossID request with:

- database: `UKIDSSDR8PLUS`
- programme: `GPS`
- table: `source`
- radius: 65 arcsec
- pairing: `all`

The archived `superseded_query_batch_files/ukidss_batch_01.tbl` is not used.
Its IDs and coordinates match the canonical batch, but its batch ID is a
descriptive string rather than the current numeric batch value.

## Run

Use Python with Astropy and Astroquery installed:

```bash
python3 run_phase1.py
```

On the machine used for the initial run, Astroquery 0.4.11 was installed in a
temporary directory. The exact invocation was:

```bash
PYTHONPATH=/private/tmp/ukidss-astroquery-0411 python3 "Maps & Catalog/Data Exploration and Visualization Scripts/Elia 2021 Molinari 2016 accepted parent clump table/ukidss_gps_dr8_astroquery_phase1/run_phase1.py"
```

The runner records a request-attempt marker before submitting the WSA request.
It refuses to submit the same Phase 1 query again if that marker exists. The
saved report should be inspected before any rerun.

The first local-only launch found that Astropy had already attached degree
units to the IPAC coordinate columns. The runner now converts them to plain
degree values before constructing `SkyCoord`; that first attempt did not
submit a WSA request.

## Phase 1 status

Astroquery's `query_region` has no `pairing` parameter, so the script uses
`query_cross_id`. In the installed Astroquery 0.4.11 implementation,
`query_cross_id_async` maps `pairing="all"` to the WSA request parameter
`nearest=1`, makes the POST, and then unconditionally raises
`NotImplementedError` before checking or parsing the response. Astroquery
received an HTTP response object from its POST helper, but its status and body
were not inspected; this does not confirm a successful WSA response. The
parameter mapping alone does not establish the server's all-pairs behavior.

Because no result table can be returned through this implementation, the
script does not write a match table and Phase 2 is disabled. Match count,
source-to-clump association, photometry, and quality flags remain unknown.
The report distinguishes zero completed queries from zero matches.

## Files

- `run_phase1.py` — validates and submits only the first 1,000-row batch.
- `phase1_batch01_input_snapshot.ecsv` — the canonical batch-1 input copied
  for review; it preserves `clump_id`, coordinates, and numeric `batch_id`.
- `phase1_query_configuration.json` — Astroquery's request parameters, with
  the 1,000 RA/Dec values omitted because they are preserved in the snapshot.
- `phase1_request_attempted.json` — prevents accidental duplicate submission.
- `phase1.log` and `phase1_report.json` — run status, exception, and hashes.

No original parent, canonical input, or archived batch file is changed.
