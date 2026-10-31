# Superseded batch-file export

This folder is archived to preserve the earlier generated files. **Do not use
these named batch files for new queries.** The current, clearly named input is
[`../query_input_batches/parent_clump_query_input_with_batch_id.tbl`](../query_input_batches/parent_clump_query_input_with_batch_id.tbl),
which contains all 17,596 clumps with numeric `batch_id` values 1–18. Select a
batch by that column in TOPCAT before a batch-sized upload.

The instructions below describe the superseded export and its original names.

This folder splits the accepted 17,596-row parent-center table into **18 IPAC
ASCII tables**: `ukidss_batch_01.tbl` through `ukidss_batch_18.tbl`. Batches 01–17
contain 1,000 clumps each; batch 18 contains 596. The original
`../gator_parent_centers_v1.tbl` is read without modification.

Each batch has `clump_id`, `ra`, `dec`, and `batch_id`. The IDs and J2000
decimal-degree PMW centers come directly from the parent table, in the same
order. `batch_id` is the filename stem, such as `ukidss_batch_01`.

- `ukidss_parent_clumps_batched.csv` lists all clumps with their batch IDs.
- `batch_summary.csv` and `batch_summary.json` list each batch's row count,
  first and last clump IDs, filename, and SHA-256 hash. The JSON also records
  the parent-table hash and validation results.
- `build_ukidss_batches.py` rebuilds the files from the original parent table.

Run from any directory with:

```bash
python3 -B "/Users/vold/Documents/Learning/Learning Center/Out of School/Academic Research & Brainstormed Topics/Astro x AI/Maps & Catalog/Data Exploration and Visualization Scripts/Elia 2021 Molinari 2016 accepted parent clump table/ukidss_query_batches/build_ukidss_batches.py"
```

The script reads every saved IPAC table back with Astropy and checks its
columns, degree units, IDs, batch IDs, and coordinates. It then confirms that
the combined batches contain every parent clump once, with no duplicates or
extras, and that the original parent-table hash is unchanged. No UKIDSS query
is performed here.

TOPCAT supports IPAC tables as an input format; load one `.tbl` at a time for
your TAP workflow. Direct TAP upload format support can vary by service. See
the [TOPCAT input-format documentation](https://www.star.bris.ac.uk/mbt/topcat/sun253/inFormats.html).
