# YSO rule diagrams — executed v2 prescription

Created by Codex on 2026-10-31 for this chat. Exact model/reasoning: unknown. These are explanatory method figures, not an independent audit or scientific validation. No pipeline outputs or policies were changed.

## Files and reproduction

Run `python plot_rules.py` with NumPy and Matplotlib. Each figure is saved in PNG (preview), PDF and SVG (paper editing). Text/lines remain vector elements; shaded grids are rasterized within the vector files.

- `01_wise_color_regions`: WISE color predicates for Class I and Class II, with Class I precedence. Earlier contaminant screening, band quality, and final AGB veto are not encoded by this plane.
- `02_g09_phase2_regions`: Phase 2 selection in dereddened colors after subtracting the implemented measured-color uncertainties. Shading assumes the Phase 2 gates pass and corrected [3.6] < 14.5. Sources with 14.5 <= [3.6] < 15 may qualify only for Class I. This is not an observed-color plot.
- `03_g09_reference_loci`: implemented reference relations for extinction inference, plus explicitly synthetic example points. No locus was fitted to this project's catalogue.
- `04_wise_color_magnitude_veto`: the two W1 brightness tests in the final AGB-like rejection; the independent W3/W4 test is omitted from the plot.

All figures are newly drawn from equations, not copied paper graphics. They contain no measured catalogue scatter and do not represent empirical class purity. Strict inequalities exclude their exact boundary, though shading resolution cannot display that distinction. Cite the original methods when using these in a paper, and retain the qualifications in the figure captions.

## What the current implementation does

GLIMPSE and AllWISE supply the eligible mid-infrared routes. UKIDSS-only entries remain in the exhaustive ledger as unclassified, with source/clump associations preserved; they do not contribute selected YSO counts. Associated 2MASS photometry supports mixed-band branches. UKIDSS magnitudes are not substituted for 2MASS.

The code implements published numerical color prescriptions, not newly fitted color thresholds. G09 supersedes the earlier G08 variant. This does not mean a word-for-word reproduction of the entire papers: the run lacks MIPS; local quality/saturation and identity gates apply; branch conflicts are withheld from primary counts; raw Phase 2 uses a documented interpretation of a printed color-excess inverse inconsistency, nonnegative excess clipping, and an explicitly hybrid absolute-extinction normalization. The primary absolute normalization uses A_H/A_K=1.55 and A_3.6/A_K=0.56. Alternatives change that normalization, not the color-boundary coefficients. These decisions remain provisional.

The authoritative operational detail is [policy v2](../../Policies/yso_classification_policy_v2.md). The actual full-run path is [run_pipeline.py](../../Runs/2026-10-25_yso_classification_v2/scripts/run_pipeline.py), which calls raw Phase 2 derivation in [yso_classifier.py](../../Runs/2026-10-25_yso_classification_v2/scripts/yso_classifier.py). The generic classifier interface also retains a precomputed Phase 2 path; it should not be confused with the production adapter.

## Original paper figures to compare

PDF page numbers are one-based for the linked arXiv versions; publisher pagination may differ.

- [Gutermuth et al. 2009, Fig. 51, PDF p. 90](https://arxiv.org/pdf/0906.0201#page=90): Phase 1 Class II color diagram.
- [Gutermuth Fig. 52, PDF p. 91](https://arxiv.org/pdf/0906.0201#page=91): extinction/reference-locus diagrams. Read with Appendix A.2, pp. 30–32.
- [Gutermuth Fig. 53, PDF p. 92](https://arxiv.org/pdf/0906.0201#page=92): Phase 2 selection diagram.
- [Koenig & Leisawitz 2014, Figs. 4–5, PDF p. 18](https://arxiv.org/pdf/1407.2262#page=18): contaminant diagrams and WISE populations/color regions.
- [K&L Figs. 6–7, PDF p. 21](https://arxiv.org/pdf/1407.2262#page=21): 2MASS/WISE and four-band WISE diagrams.
- [K&L Figs. 8–9, PDF p. 24](https://arxiv.org/pdf/1407.2262#page=24): color–magnitude diagrams, including AGB rejection.

Original paper graphics are linked, not copied into this folder. Newly drawn figures here should be described as illustrations of the specified equations, not reproductions of the authors' observed samples.
