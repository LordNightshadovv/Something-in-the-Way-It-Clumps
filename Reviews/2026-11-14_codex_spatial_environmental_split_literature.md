# Spatial and environmental holdouts for Hi-GAL clump models

Authoring agent/tool: Codex, primary assistant; web search and local file inspection.
Model / reasoning effort: unknown / unknown.
Date: 2026-11-14.
Source chat/session: unknown.
Contributors and roles: Codex searched sources, synthesized evidence, and proposed adaptations; no subagents.
Independence: implementation author proposing and reviewing a future design; not independent validation.
Attribution evidence: current chat and saved write record.
Revision history: 2026-11-14, Codex, initial synthesis.

## Question and scope

How should matched catalog and CNN models be evaluated on geographically separated Hi-GAL clumps, including regions with different gas and star-formation conditions? This is a focused literature search, not a systematic review. Include original methodological studies with explicit spatial/environmental validation, an astronomy region-transfer experiment, and Hi-GAL environmental measurements. Exclude generic random-split applications as evidence for transfer. Astronomy measurements motivate descriptors; they do not validate an ML split.

The current parent sample comprises 17,596 accepted clumps in 10 <= Galactic longitude <= 60 degrees and |latitude| <= 1 degree. The task is to design evaluation; no folds or model results were created here.

## What the literature establishes

### Roberts et al. (2017): match validation to the prediction task

**Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure**, Ecography 40, 913–929. DOI: [10.1111/ecog.02881](https://doi.org/10.1111/ecog.02881). [Author-hosted full text](https://www.biom.uni-freiburg.de/mitarbeiter/dormann/roberts-et-al-2017-ecography.pdf/at_download/file).

Ecological review, simulations and case studies demonstrate optimistic errors from random validation under dependence. Their Table 1 distinguishes blocking in dependence structure from blocking in predictor space. Blocks can inadvertently force extrapolation, making them pessimistic for interpolation. This supports separate geographic-transfer and environmental-extrapolation evaluations, not a universally best split or guaranteed improvement in accuracy. It is not an astronomical experiment.

### Valavi et al. (2019): implementable spatial and environmental folds

**blockCV: An R package for generating spatially or environmentally separated folds for k-fold cross-validation of species distribution models**, Methods in Ecology and Evolution 10, 225–232. DOI: [10.1111/2041-210X.13107](https://doi.org/10.1111/2041-210X.13107).

Sections 4–5 describe geographic blocks, buffers, environmental k-means clusters, and variogram-based guidance for block size. Environmental folds group similar continuous covariates; they need not be contiguous on a map. Predictor autocorrelation can guide an initial separation scale before fitting a model; residual dependence can inform subsequent checks. These are practical published methods, not proof that any selected block width is independent. Earth-coordinate software needs care for Galactic coordinates; do not blindly apply a terrestrial projection to the sky.

### Wenger & Olden (2012): geographic bands chosen to probe environmental transfer

**Assessing transferability of ecological models: an underappreciated aspect of statistical validation**, Methods in Ecology and Evolution 3, 260–267. DOI: [10.1111/j.2041-210X.2011.00170.x](https://doi.org/10.1111/j.2041-210X.2011.00170.x).

They analyze brook/brown trout occurrence using western-US fish records and contrast transferability with ordinary validation. Latitudinal bands were chosen to roughly separate climatic conditions. Some models transferred poorly despite the usefulness of ordinary validation for other purposes. This is a close methodological precedent for selecting geographic regions along measured environmental contrasts, but climate bands are not Galactic gas regions. Publisher-indexed methods/results were accessible; direct full-page retrieval was intermittently blocked.

### Cornu & Montillaud (2021): actual astronomy region transfer

**A neural network-based methodology to select young stellar object candidates from IR surveys**, A&A 647, A116. DOI: [10.1051/0004-6361/202038516](https://doi.org/10.1051/0004-6361/202038516). [Full text](https://arxiv.org/pdf/2010.01601).

They compare training/testing across Orion and NGC 2264 and combined nearby-region datasets. Their discussion reports Class-I recall of 94.1% for O–O versus 82.2% for O–N, illustrating region-dependent performance; mixed-region training benefits from additional diversity. These are individual-source infrared photometry classifications, with labels derived from photometric rules. They are not CNN clump cutouts, clump-level aggregate labels, or environmental clustering of the Galactic plane. Use this paper to justify measuring cross-region transfer, not to claim our split is an exact replication.

### Meyer & Pebesma (2021): measure how unfamiliar a held-out region is

**Predicting into unknown space? Estimating the area of applicability of spatial prediction models**, Methods in Ecology and Evolution 12, 1620–1633. DOI: [10.1111/2041-210X.13650](https://doi.org/10.1111/2041-210X.13650).

They define a nearest-training-point dissimilarity index in scaled, importance-weighted predictor space and a cross-validation-derived applicability threshold. Simulation errors agree with CV inside the applicability area but not outside it. This provides a diagnostic for whether a held-out block actually tests environmental novelty. It is not a guarantee against unmeasured physical differences. Scaling, feature weighting and applicability thresholds must be learned within the appropriate training folds; CNN embeddings require a separate justified adaptation.

### Ragan et al. (2016): physical descriptors, not an ML validation recipe

**The prevalence of star formation as a function of Galactocentric radius**, MNRAS 462, 3123–3129. DOI: [10.1093/mnras/stw1870](https://doi.org/10.1093/mnras/stw1870). [Author manuscript](https://arxiv.org/abs/1607.07626).

They define a star-forming fraction from the proportion of Hi-GAL sources with 70-micron counterparts. Their Galactic radial analysis does not find significant SFF enhancements at the spiral-arm radii considered. Therefore named spiral-arm directions alone do not establish different star-formation productivity. SFF is a fraction/proxy, not a star-formation rate. This supports measuring contrasts rather than assuming them, but does not demonstrate environmental cross-validation.

## Proposed project design — our adaptation, not a published Hi-GAL recipe

Use two complementary evaluations with identical object IDs, labels, folds and exclusions for the catalog model and CNN.

1. **Baseline geographic transfer:** divide the longitude strip into contiguous blocks; withhold entire blocks. Estimate correlation scales on development data, inspect directional dependence along/across the plane, and predeclare a small block-width/buffer sensitivity analysis. Do not assert that an archive tile is an independent cloud. Record edge offsets because shifting the grid can change memberships. Avoid choosing the width that yields the most flattering score.
2. **Additional environmental transfer:** retain contiguous base blocks and summarize each with a small predeclared set of environmental descriptors. Withhold geographically separate blocks belonging to a designated environmental regime, such as high versus low column-density surroundings. Holding out one high-density block while training on other high-density blocks tests location transfer within that regime; holding out every block of that regime tests extrapolation. Report them as different experiments.
3. **Characterize novelty:** compare train/test descriptor distributions and quantify predictor-space dissimilarity. A large angular separation does not guarantee novelty; identical predictor ranges do not guarantee identical conditional relationships.

Environmental k-means applied directly to individual clumps would scatter the folds across the sky and could retain local leakage. Clustering whole spatial blocks, or enforcing contiguity, is the proposed adaptation. Spatial separation and environmental contrast must be checked separately. Contiguous environmental segmentation is possible, but costs more methodological complexity and is not automatically better than fixed blocks annotated with their environments.

Before assigning folds, keep duplicated objects, repeated views, shared YSO labels/entities and overlapping CNN cutouts in the same partition, or remove boundary cases with a documented buffer. A buffer must cover actual cutout overlap and may need to be larger for astrophysical dependence. Angular non-overlap does not establish physical independence. Connected groups crossing boundaries must not be split merely to preserve a neat rectangle.

Use blocked validation inside training for tuning; leave outer test regions untouched. Compute imputation/scaling, feature selection, CNN normalization learned from data, augmentation sources, and calibration using training data only. External unlabeled environment maps may define a prespecified benchmark partition, but disclose that use; do not tune its boundaries with held-out labels or performance.

Report per-region and macro-averaged performance alongside pooled metrics, sample sizes, class prevalence, observational coverage, distance distributions and uncertainty across regions. Keep separate goals for YSO presence and YSO class/count. Evaluate distribution shifts without automatically interpreting performance differences as changed physics: label completeness, extinction, crowding, resolution and distance can also shift.

## Environmental quantities: what can we actually infer?

| Desired property | Candidate descriptor | Main limitation |
|---|---|---|
| Dense gas surroundings | Independently derived dust column-density map, or background-scale column-density summaries outside each target | A surface column is not a volume density; projection mixes clouds. Single-band brightness also depends on temperature and opacity. |
| Mass concentration | Median clump mass/surface density and its distribution; dense-gas mass per defined physical area if distances permit | Summed mass per square degree is not physical surface density. Distance and completeness strongly affect mass summaries. |
| Star-forming activity | External HII/free-free or independently constructed SFR tracers; 70-micron SFF as a clearly labeled diagnostic | Avoid constructing the split from the same YSO labels/counts being predicted. SFF is neither an independent YSO truth label nor an SFR measurement. |
| Galactic environment | Galactocentric radius or arm membership with distance/velocity information | Longitude is a viewing direction; a sky sector is not a unique arm or Galactocentric radius. Our 10–60 degree footprint excludes the central sky field near l=0. |
| Observational difficulty | Background brightness, crowding, coverage, noise and heliocentric distance | These are essential controls, but represent observation conditions as well as astrophysics. |

A feature is not forbidden for defining a stress test merely because it is also a predictive input. Such a holdout intentionally asks about unfamiliar input regimes. The key is to label that result as extrapolation, separate it from normal-use accuracy, and prevent target leakage. A final deployed model can be refit using broad data after evaluation choices are frozen.

## Recommended next step

Build a per-block descriptor and coverage table without fitting either model or using target labels to select regions. Start with contiguous sky blocks plus independent environmental summaries, then specify an additional environmental stress test. No source found in this focused search establishes a ready-made Hi-GAL CNN split using precisely gas density, regional SFR and mass concentration; that combined design is ours and must be validated.

## Image-product implications

The current downloads are ESA pipeline maps, not ROMAGAL. PACS JScanam Level2.5 preserves extended and compact emission but does not set the absolute background zero level; see the [PACS Point Source Catalogue explanatory supplement](https://irsa.ipac.caltech.edu/data/Herschel/PPSC/docs/HPPSC_Explanatory_Supplement.pdf). Do not use raw tile offsets as environmental distinctions. PACS maps are in Jy/pixel, while these SPIRE extended maps are in MJy/sr; their sampling and beams differ. DS9 display stretches change appearance only. Multi-band CNN preparation requires an explicit WCS, unit, masking and resolution policy, not treating the saved arrays as already aligned channels.
