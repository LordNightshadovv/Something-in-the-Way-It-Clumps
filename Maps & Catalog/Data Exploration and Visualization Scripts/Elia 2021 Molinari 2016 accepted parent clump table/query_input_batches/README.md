# Parent-clump query input with numeric batch IDs

**Use `parent_clump_query_input_with_batch_id.tbl` as the canonical query-input
table.** It contains all 17,596 accepted parent clumps once, with columns
`clump_id`, `ra`, `dec`, and numeric `batch_id`. Rows 1–1,000 have `batch_id=1`,
rows 1,001–2,000 have `batch_id=2`, and so on through `batch_id=18` (596 rows).
The RA and Dec are the original matched Molinari PMW J2000 centers in decimal
degrees. The original `../gator_parent_centers_v1.tbl` is unchanged.

`batch_summary.csv` and `batch_summary.json` give the row count, first clump
ID, and last clump ID for each of the 18 groups. The JSON also records source
and output hashes and the completeness checks.

## Using the batch ID

- In TOPCAT, load the IPAC `.tbl`, select a row subset such as `batch_id == 1`,
  and use that subset for a TAP upload. TOPCAT's TAP client uploads the current
  apparent table, which honors the row subset.
- In the Gator web interface, `batch_id` is metadata, not a command to run
  separate searches. To submit only one 1,000-row group, export the selected
  subset from TOPCAT as a query-input table and upload that subset to Gator.
  Uploading the full 17,596-row file to Gator would query all its rows.
- Give downloaded result files separate names, for example
  `ukidss_results_batch_01`, so they cannot be mistaken for this query input.

The Gator [multi-position documentation](https://irsa.ipac.caltech.edu/applications/Gator/GatorAid/irsa/upload.html)
says input columns are carried into its output with a suffix, usually `_01`.
Therefore a Gator result may label this field `batch_id_01`. TOPCAT's
[TAP documentation](https://www.star.bris.ac.uk/~mbt/topcat/sun253/TapTableLoadDialog_query.html)
explains that its current row subset applies to table uploads.

## Rebuild and validation

Run from any directory:

```bash
python3 -B "/Users/vold/Documents/Learning/Learning Center/Out of School/Academic Research & Brainstormed Topics/Astro x AI/Maps & Catalog/Data Exploration and Visualization Scripts/Elia 2021 Molinari 2016 accepted parent clump table/query_input_batches/build_query_input_with_batch_id.py"
```

The script reads the original parent file, writes the new IPAC table, reads it
back with Astropy, and checks row count, numeric batch IDs, coordinate values,
unique clump IDs, complete parent coverage, and unchanged source hash. It does
not query UKIDSS or alter the original parent table.
