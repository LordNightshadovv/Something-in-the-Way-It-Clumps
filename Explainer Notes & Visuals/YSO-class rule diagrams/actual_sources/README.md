# Actual-source overlays

Created by Codex, 2026-10-31. These are observational overlays of saved native classifications, not a new classification run or independent review.

Reproduce from the parent directory with `python plot_rules.py --sources`. Requires pandas, pyarrow, NumPy, and Matplotlib. `source_overlay.py` reads native_classifications.parquet and the existing unique-survey photometry, using the production photometry adapters. Source IDs are unique within each native survey. No A–D entity merging or primary counting filters are applied, and points across different surveys must not be added as unique astrophysical objects.

PNG previews and PDF/SVG paper exports are supplied. Scatter points and region meshes are rasterized; axes/text/lines are vector elements. Original equation-only figures in the parent folder are retained.

## Plot populations

- WISE color diagram: 2,694 native AllWISE detections with usable W1/W2/W3 according to saved quality gates.
- G09 Phase 2 diagram: 32,499 Phase 2 eligible detections with corrected [3.6] < 14.5. This common brightness slice makes the two color-class regions interpretable without a third axis. It excludes the two additional eligible detections outside this brightness slice.
- Loci: all 32,501 Phase 2 eligible detections, split by the recorded with-J and no-J dereddening routes. These are observed colors. The intrinsic loci are reference relations, not curves fitted to the scatter. No synthetic points remain.
- WISE color–magnitude diagram: 16,230 native detections with usable W1/W2, regardless of W3 eligibility. AGB-like rejection applies only after a YSO selection, so gray sources may lie in the shaded veto area.

Color marks the saved final native label, including later vetoes or additional branches; it need not equal the color-only selection region. Background sources are light gray; contaminant flags purple; Class II blue; Class I orange. Pale blue/orange backgrounds retain the equation-only region coding. Error bars are not drawn. Color-error subtraction is already included in the Phase 2 coordinates, using the same independent-band uncertainty assumption as production; full extinction/locus uncertainty is not propagated.

No random downsampling is used. Fixed axes retain the earlier rule-focused views, so not all eligible points are visible. Each panel reports visible/eligible counts; counts.json records the out-of-view totals. Point CSVs include every eligible plotted-population source, including off-panel sources, and a within_axes flag. Legend counts describe the eligible population, not only points within the displayed bounds.

For manuscript use, retain the native-detection denominator and eligibility information in captions. These panels do not show all selected YSOs: in particular, there is no four-band G09 Phase 1 panel in this figure set. Cite G09 and K&L as listed in the parent README.
