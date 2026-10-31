# Your 16-clump review exercise

Open `index.html` in a browser. All case data, backgrounds and controls work locally; the online links are only for checking image provenance. Keep this folder together if moving it.

This exercise now references the separately saved 20 October G3 run. Historical E0 results remain available for comparison. Column I and the source inspector identify actual retained G3 records. Your observations are yours to record; numeric checks are collapsed until you reveal them.

## First sitting: C01, clump 6671

1. Open C01 and hide the three catalog layers. Look at the 350 µm image first. The solid green ellipse uses G3; the dashed orange ellipse uses E0. Decide which orientation follows the emission better, and note any uncertainty. Neither ellipse has been refitted to these display pixels.
2. Open the original `higal_parent_clumps_v1.csv`, identified by its complete path on the page. Do not sort it before using the cell addresses. Row **1179** has clump ID **6671** in **B1179**. **AF1179** is FWHMA ≈ 28.09″, **AG1179** is FWHMB ≈ 45.97″, and **AH1179** is PA ≈ 39.60°. A is shorter here. The ellipse semi-axes are approximately 14.045″ and 22.985″. Retain the stored A/B order.
3. Expand the original-catalog panel. In the Molinari PMW FITS table, open HDU 1 (first table) and locate record **57595**, or search Name = `HIGALPM012.9877+0.3549`. Compare its `FWHMA`, `FWHMB` and `PA` fields with the CSV. A FITS viewer may count rows from 0; in that case use index 57594. Searching by Name avoids this ambiguity.
4. Restore GLIMPSE. Click **G005** in the small source table. The exercise grid has its RA in **D6**, Dec in **E6**, Galactic west offset in **F6**, and north offset in **G6**. These are exercise-grid cells, not original-file cells. Its original GLIMPSE file record is **247967**, at physical text line **248155**, with designation `SSTGLMC G012.9859+00.3587`. Check fields `ra` and `dec` there. The saved E0 retained table has it at record **25354**, column `ellipse_q`.
5. Use the displayed west/north offsets and the equation on the case page to calculate q. Use degrees for PA. Decide whether q ≤ 1 before opening “Reveal calculation check for this source.” Do not round the inputs early when working close to the boundary.
6. Repeat with **U167**. Its exact UKIDSS sourceID is `438401607902`. Compare the raw coordinates and its old/new membership. The inspector labels each output version separately. “Not retained” means absent from that version’s filtered output for this clump, not absent from the raw catalog.
7. Look at W1. Decide what the image can tell you about a counterpart, and what it cannot resolve. An inside-ellipse point is a projected association, not automatically a YSO or a physical member.
8. Write your observation, calculation, judgment and uncertainty in the notes box. Download your notes before changing browsers.

## Next cases

- **C07:** repeat the boundary exercise on another clump.
- **C09–C10:** examine crowding and competing counterparts; hide UKIDSS initially, then restore it.
- **C11:** distinguish zero raw query pairings from zero retained members. A missing return alone cannot establish a survey coverage gap.
- **C12–C13:** contrast exact-name and near-threshold positional parent matches. For positional cases, the page gives both nearest PMW candidates and their original FITS records. Verify d1/d2; record what evidence would justify accepting the match.
- **C14–C15:** search the same survey source ID in both pages. One detection can have two source–clump associations without becoming two independent stars. Compare q for the two different ellipses.
- **C16:** inspect the survey-product boundary question.
- Complete **C02–C06 and C08** as independent repeats. Each has its own specific prompt.

## How to inspect the original file without loading a huge table

The web inspector displays all original raw fields for a source. For an independent read directly from the saved catalog, use the supplied read-only helper:

```sh
/Users/vold/opt/anaconda3/bin/python locate_original.py C01 G005
/Users/vold/opt/anaconda3/bin/python locate_original.py C01 U167
```

Run these from this review folder. The first command reads the identified physical IPAC line; the second reads the original Parquet row group. Neither edits the original. In a table viewer, filtering by source ID plus clump ID is an equally valid manual locator. Preserve UKIDSS IDs as exact integers or text, not rounded display values.

## Scope and evidence

- 16 intentionally selected parents, not a representative random sample for estimating an error rate.
- 32 observed cutouts: ESA/HSA SPIRE350 and CDS AllWISE W1 HiPS. These are resampled visualization products; no flux measurements or historical extraction reproductions are claimed.
- All original 65″ query pairings for these clumps are available, including sources outside the existing E0 ellipse.
- Geometry is copied from the accepted parent table and checked against original Molinari rows. Full-precision source coordinates come from the saved query files.
- `validation.json` records the original-row and saved-count checks. `image_manifest.json` records download URLs and image hashes.
- No production data, matching rules or global configuration was changed. The global `matching_config.yaml` still contains the older USB data root; these exercise builders locate the restored project files directly.
- All selected parents have usable geometry. This set does not empirically test missing-geometry cases; that treatment still needs a documented rule.

Builders: `prepare.py`, `fetch_images.py`, `verify.py`, then `render.py`. They write only this review folder. Image fetching requires network access. The existing PA evidence is in the sibling `2026-10-11_pa_convention_resolution/PA_convention_report.md`.
