# AAS custom CSL validation report

Authoring agent/tool: Codex; Python/lxml, citeproc-js, and shell used for implementation and checks.
Model / reasoning effort: unknown / unknown.
Date: 2026-11-11 (Asia/Singapore).
Source chat/session: 01a1ca9e-5ac5-72f2-b43a-587e139f58f0.
Contributors and roles: Chris Lowder (original style author), Sebastian Karcher (original contributor); Codex (custom implementation, requirements assessment, test design/execution, and this report). Original contributors did not review this adaptation.
Independence: implementation author reviewing own work; no independent review.
Attribution evidence: current chat/write record and explicit credits in both source CSL files.
Revision history: 2026-11-11, Codex, initial implementation and validation report.

## Result

XML parsing, CSL 1.0.2 Relax NG, and CSL Schematron checks pass. All 28 exact-output regression assertions pass in citeproc-js 2.4.63. One additional publisher-compliance check fails: truncated bibliography group placement. This is an installable custom style with documented limitations, not a claim of complete AAS compliance or native Zotero UI certification.

## Sources and audit

Normative sources, retrieved 2026-11-11: [AAS references](https://journals.aas.org/references/) (R), [AAS style guide](https://journals.aas.org/aas-style-guide/) (S), and [AASTeX guide](https://journals.aas.org/aastexguide/) (G). Technical sources: [CSL specification](https://docs.citationstyles.org/en/stable/specification.html), [upstream CSL](https://raw.githubusercontent.com/citation-style-language/styles/master/the-astrophysical-journal.csl), and [current AASTeX downloads](https://journals.aas.org/aastex-package-for-manuscript-preparation/).

The supplied CSL and freshly fetched upstream style differ only in the updated timestamp (supplied: 2017-05-23; upstream: 2012-12-12); formatting is identical. The adaptation starts from the downloaded upstream file and preserves author/contributor/license credits. Original files remain unchanged. Source download hashes are in `sources/provenance.json`.

The guide's linked 2018 `aasjournal.bst` is historical. The download page instead offers AASTeX 7.0.2 and `aasjournalv7.1.bst`; both v7 and v7.1 BST files were inspected. The newer file confirms initialized citation names, the five-author threshold, repository/version output, and DOI precedence. Its `sort.format.names` still contains an eight-author threshold and first-author sentinel branch, inconsistent with the current written rule; this implementation does not adopt that discrepancy. No BibTeX compilation was performed.

The requested Zotero style-editing documentation could not be retrieved (web error; direct URL returned HTTP 404). Unique independent style identity and syntax were checked against the CSL schema instead. Installation steps follow the user's requested Zotero workflow and were not exercised in the GUI.

## Requirements matrix

| Rule | Original behavior | Custom behavior / status | Authority |
|---|---|---|---|
| Initial-bearing citations | Surname only | Given initials before surname | R; S Citations; G §2.14.3 |
| One/two/three-plus citation authors | Threshold already correct | Preserved; ampersand, et al., no year comma tested | R |
| Citation order | Author-first; year collapse | Year then author; collapse removed to preserve chronological order | S Citations |
| Ambiguity | Year suffix enabled | Retained; matching initials and different coauthors tested | R |
| Bibliography author counts | Five/three threshold correct | Preserved and tested | R |
| Alphabetization / repeated groups | Author then year | Displayed-author key then year/title; special truncated-group placement unresolved | R |
| Author/year punctuation | Forced terminal author period | Removed extra suffix; initialized personal names retain their own punctuation | R examples |
| Journal abbreviations and identifiers | Short title, volume, first page | Preserved; number fallback added; metadata still required | R |
| DOI presence | URL only | DOI URL preferred; URL fallback; no duplicate URL | R; v7.1 BST |
| Article titles / PSJ exception | Omitted | Omitted for ApJ; no PSJ mode | R; G |
| Books | Address and page output | Publisher without address; bibliography pages omitted | R Book example |
| Collections / proceedings | Series unsupported | Series/number, container, editors, publisher, first page | R examples |
| Software / datasets | Missing title/version; generic publisher format | Title, version/access date, repository, DOI | R Repository Formatting |
| Preprints | No dedicated branch | Archive/identifier/version/status; publication checks remain manual | R Unpublished Material |
| Other durable documents | Partial generic rendering | Title, genre/number, publisher, version/access date, URL/DOI | R Other Online Sources |
| Eligibility / citation completeness | No enforcement | Still a manuscript-author responsibility | R; S |
| Coexistence / attribution | Official style identity | Unique title/ID/self-link; credits and CC BY-SA retained | CSL specification |

## Executed validation

From the package directory:

```sh
node test.cjs
/tmp/aas-csl-venv/bin/python validate.py
```

`validate.py` parses XML using lxml, converts the official v1.0.2 compact schema using rnc2rng, validates with Relax NG, and runs the bundled CSL Schematron checks. All returned success. `test.cjs` uses the npm `citeproc` package (2.4.63), the JavaScript processor used by Zotero, with bundled English locale snapshots. It does not test Zotero's application build or field export layer. Reproducible installation commands are in README.

Fixtures mix publisher examples with explicitly synthetic edge cases. They exercise processor behavior, not verification of each publication's identity. In particular, Press's supplied initials follow the AAS example verbatim; synthetic coauthors fill author-count tests. A compound-surname fixture was corrected to keep “Zapatero Osorio” in one family-name field before the final successful run.

## Expected and actual rendered output

Expected values were authored separately in `test.cjs`; actual values below come from the executed processor. Markdown escaping only is applied here. All outputs use plain text; document typography/hyperlink behavior is not tested.

| Test | Expected | Actual | Result |
|---|---|---|---|
| citation hale | (G. E. Hale 1929) | (G. E. Hale 1929) | PASS |
| citation press | (G. B. Press & W. H. Rybicki 1992) | (G. B. Press & W. H. Rybicki 1992) | PASS |
| citation goodman | (A. A. Goodman et al. 2003) | (A. A. Goodman et al. 2003) | PASS |
| citation five | (A. Alpha et al. 2020) | (A. Alpha et al. 2020) | PASS |
| citation six | (A. Alpha et al. 2021) | (A. Alpha et al. 2021) | PASS |
| citation smith-j | (J. Smith 2025) | (J. Smith 2025) | PASS |
| citation smith-r | (R. Smith 2025) | (R. Smith 2025) | PASS |
| citation smith-a | (J. Smith et al. 2025a) | (J. Smith et al. 2025a) | PASS |
| citation smith-b | (J. Smith et al. 2025b) | (J. Smith et al. 2025b) | PASS |
| chronological cluster | (G. E. Hale 1929; G. B. Press & W. H. Rybicki 1992; A. A. Goodman et al. 2003) | (G. E. Hale 1929; G. B. Press & W. H. Rybicki 1992; A. A. Goodman et al. 2003) | PASS |
| same-year alphabetic cluster | (J. Smith 2025; R. Smith 2025) | (J. Smith 2025; R. Smith 2025) | PASS |
| narrative composite | G. E. Hale (1929) | G. E. Hale (1929) | PASS |
| suppress author | (1929) | (1929) | PASS |
| bibliography doi | Martín, E. L., Rebolo, R., & Zapatero Osorio, M. R. 1996, ApJ, 469, 706, https://doi.org/10.1086/177817 | Martín, E. L., Rebolo, R., & Zapatero Osorio, M. R. 1996, ApJ, 469, 706, https://doi.org/10.1086/177817 | PASS |
| bibliography five | Alpha, A., Beta, B., Gamma, C., Delta, D., & Epsilon, E. 2020, ApJ, 900, 42 | Alpha, A., Beta, B., Gamma, C., Delta, D., & Epsilon, E. 2020, ApJ, 900, 42 | PASS |
| bibliography six | Alpha, A., Beta, B., Gamma, C., et al. 2021, ApJ, 900, 42 | Alpha, A., Beta, B., Gamma, C., et al. 2021, ApJ, 900, 42 | PASS |
| bibliography no-doi | Url, U. 2022, ApJ, 900, 42, https://example.org/stable-record | Url, U. 2022, ApJ, 900, 42, https://example.org/stable-record | PASS |
| bibliography article-id | Aguirre, J. E., Ginsburg, A. G., Dunham, M. K., et al. 2011, ApJS, 192, 4, https://doi.org/10.1088/0067-0049/192/1/4 | Aguirre, J. E., Ginsburg, A. G., Dunham, M. K., et al. 2011, ApJS, 192, 4, https://doi.org/10.1088/0067-0049/192/1/4 | PASS |
| bibliography number-id | Number, N. 2023, ApJ, 900, e123 | Number, N. 2023, ApJ, 900, e123 | PASS |
| bibliography book | Abramowitz, M., & Stegun, I. A. 1972, Handbook of Mathematical Functions (Dover) | Abramowitz, M., & Stegun, I. A. 1972, Handbook of Mathematical Functions (Dover) | PASS |
| bibliography conference | Salpeter, E. E., & Wasserman, I. M. 1993, in ASPC 36, Planets around Pulsars, ed. J. A. Phillips, S. E. Thorsett, & S. R. Kulkarni (Astronomical Society of the Pacific), 345 | Salpeter, E. E., & Wasserman, I. M. 1993, in ASPC 36, Planets around Pulsars, ed. J. A. Phillips, S. E. Thorsett, & S. R. Kulkarni (Astronomical Society of the Pacific), 345 | PASS |
| bibliography software | Corrales, L. 2015, dust: Calculate the intensity of dust scattering halos in the X-ray, v1.0, Zenodo, https://doi.org/10.5281/zenodo.15991 | Corrales, L. 2015, dust: Calculate the intensity of dust scattering halos in the X-ray, v1.0, Zenodo, https://doi.org/10.5281/zenodo.15991 | PASS |
| bibliography dataset | NASA Exoplanet Science Institute 2020, Planetary Systems Table, accessed 2025-08-17, IPAC, https://doi.org/10.26133/NEA12 | NASA Exoplanet Science Institute 2020, Planetary Systems Table, accessed 2025-08-17, IPAC, https://doi.org/10.26133/NEA12 | PASS |
| bibliography preprint | Preprint, P. 2024, arXiv, 2401.12345v2, v2, submitted to ApJ, https://arxiv.org/abs/2401.12345 | Preprint, P. 2024, arXiv, 2401.12345v2, v2, submitted to ApJ, https://arxiv.org/abs/2401.12345 | PASS |
| missing DOI and URL gives no dangling punctuation | Hale, G. E. 1929, ApJ, 900, 42 | Hale, G. E. 1929, ApJ, 900, 42 | PASS |
| same-year suffix in bibliography a | Smith, J., Thomas, T., & Jones, C. 2025a, ApJ, 900, 42 | Smith, J., Thomas, T., & Jones, C. 2025a, ApJ, 900, 42 | PASS |
| same-year suffix in bibliography b | Smith, J., Williams, T., & Jones, A. 2025b, ApJ, 900, 42 | Smith, J., Williams, T., & Jones, A. 2025b, ApJ, 900, 42 | PASS |
| identical initials use suffixes | (J. Smith 2025a; J. Smith 2025b) | (J. Smith 2025a; J. Smith 2025b) | PASS |

## Outstanding compliance issues and practical limits

- **Confirmed sorting discrepancy:** for fixtures sharing Alpha/Beta/Gamma, AAS expects `five, six`; actual bibliography order is `six, five`. CSL truncates the sort key without inserting a sortable et-al sentinel. A separate macro with an et-al prefix was probed and did not change processor sorting. No reliable standard-CSL author-count conditional was available for the AAS sentinel. This remains a manual final-proof check; regression success must not be read as compliance success.
- The dataset example uses a date-only access value and uniform author-year punctuation, while AAS's specific example has a full timestamp and a parenthesized year. The required provenance fields are present; exact typography is not matched. Citation authors must preserve a more precise timestamp separately when needed.
- Proceedings use `in` before the series/container, matching general collection conventions; the Salpeter example on the publisher page omits `in`. Series abbreviations are metadata-dependent.
- Bare DOI input is required; CSL cannot sanitize arbitrary DOI URLs/prefixes. Journal abbreviations, missing metadata, publishing status, and eligibility of references need author review.
- Native Zotero installation, word-processor field interaction, and item-to-CSL mappings were not exercised. Narrative output was rendered via citeproc-js composite mode, with a separate omit-author check. Abstract-specific citation rules and automatic citation of companion data/software publications are outside a CSL style's capabilities.

## Artifacts

Install only `the-astrophysical-journal-aas-current-custom.csl`. `fixtures.json`, `test.cjs`, `validate.py`, `test-results.json`, the dependency lockfile, schema, locale snapshots, and source provenance support reproduction. `validation-report.md` is a compatibility symlink to this dated Codex-authored report. No unrelated research data, manuscripts, frozen reviews, or upstream repositories were changed.
