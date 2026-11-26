# The Astrophysical Journal (AAS Current — Custom)

Custom independent Zotero CSL style, researched and tested on 11 November 2026. This is not an official or AAS-endorsed style. Original style authors Chris Lowder and Sebastian Karcher retain attribution; the adaptation is by Codex. The CSL retains its CC BY-SA 3.0 license.

## Install

Download or select `the-astrophysical-journal-aas-current-custom.csl`. In Zotero, open **Settings → Cite → Styles → +**, and select that file. In your word processor's Zotero Document Preferences, select **The Astrophysical Journal (AAS Current — Custom)** and refresh. Its unique ID permits coexistence with the original. No existing style was overwritten or installed automatically.

## Changes

- Initials precede surnames in citations; two authors use an ampersand and three or more use et al. Citation clusters sort by year, then author. Year suffixes resolve ambiguous citations without expanding author lists.
- Bibliographies retain all authors through five, then the first three and et al. The unnecessary author-ending period is removed, including for corporate authors.
- DOI links take precedence over URLs. Journal entries omit article titles and use the journal abbreviation supplied in metadata, volume, and first page/article identifier.
- Books omit specific cited pages and publisher addresses. Collections/proceedings include editors and series metadata. Dataset/software records include titles, versions (or access dates), repositories, and identifiers. Preprints can include archive, identifier, version, and submission status.

## Metadata and scope

Use separate given-name and family-name fields; keep compound surnames together. Corporate creators need single-field/literal names. The style cannot correct imported metadata or discover DOIs. Put **only the bare identifier** (`10.…`) in DOI, not a DOI URL or `doi:` prefix: standard CSL cannot strip these prefixes. When DOI is absent, a supplied URL is retained; neither is invented.

Use the ADS journal abbreviation in Zotero's **Journal Abbr** field (only on the *Journal Article* item type, under *Publication*; the label may be translated if Zotero's UI is not English). A generic automatic abbreviation may differ from ADS: when Journal Abbr is empty, Zotero can substitute its own ISO-style abbreviation (e.g. "Astrophys. J."). To fill the field in bulk, run `zotero-fill-journal-abbr.js` (instructions at its top; dry run by default). Its table uses AASTeX 7.0.1's journal macros, plus ADS bibstems where AAS's references page prefers them (e.g. `Natur`, not AASTeX's "Nature") or the journal is missing from AASTeX; entries marked `[A]` should be spot-checked against ADS. Full journal names are a fallback, not a claim of correct abbreviation. Put a journal article number in Pages; CSL `number` is a tested fallback when `page` is absent. Books' cited pages belong in citation locators, not their bibliography entries.

The fixture uses standard CSL-JSON `software` and `dataset` types with `title`, `version`, `publisher` (repository), and `DOI`; `archive` is a repository fallback. For preprints (`article`), use `archive`, `archive_location`, `number` (Zotero's Archive ID, e.g. `arXiv:2508.07859`), `version`, and `status`. Check exported CSL JSON if your Zotero item type or Extra-field mappings do not supply these fields. Native Zotero import/export field mappings were not tested in a running Zotero application. Preprint IDs and versions in the fixture are synthetic; do not reuse them as real references.

Cite both a dataset/software release and its canonical paper when required by its creators. The style cannot choose those records, verify publication status, or exclude inappropriate web pages/private communications. General changing websites should usually be cited in footnotes under AAS guidance, not added to this bibliography. Stable documents can use the generic titled entry with publisher, version/access date, and URL.

## Known limitations

**AAS's et-al-last bibliography ordering is implemented, with one residual edge case.** The bibliography sorts on (1) the first three authors, (2) the author count capped at 6 (a `form="count"` helper macro), so every "et al." entry sorts after explicit entries sharing those three authors, (3) the displayed author list, then (4) year and (5) title. Residual case: when two entries share the first three authors and have four and five authors respectively, the four-author entry always sorts first, even if its fourth author is alphabetically later. Check such groups by hand. (Including the "et al." term in the sort key does not work: citeproc-js drops it from sort keys.)

Narrative citations passed citeproc-js composite-mode and suppress-author tests. Whether a word-processor UI exposes composite mode depends on that integration. Zotero's Omit Author workflow supports a manually typed initial-bearing author name followed by the generated year citation. No running Zotero GUI or word-processor integration was tested.

CSL dates retain day precision, not access timestamps. Dataset access wording is normalized to `accessed YYYY-MM-DD`; it is not a byte-for-byte reproduction of AAS's timestamp example. Chapters/proceedings without a series print `in <container>`; with a series they print `<series> <number>, <container>` without `in`, following AAS's ASPC example. These formatting differences are disclosed in the report. For PSJ, AAS lets authors give titles for all references: install `the-planetary-science-journal-aas-current-custom.csl` as a second style (identical except journal articles and preprints print their title). CSL cannot switch on the journal name, so the two styles stay separate. PhD theses print `Title, PhD thesis, School`, following AAS's `aasjournal.bst`; the CSL cannot tell master's theses (which the .bst prints without a title) apart by type, so delete those titles by hand if needed. It cannot automatically implement abstract-specific citation restrictions.

## Reproduce checks

Requires Node.js and Python 3:

```sh
npm ci
python3 -m venv .venv
.venv/bin/pip install -r requirements-validation.txt
.venv/bin/python validate.py
.venv/bin/python validate.py the-planetary-science-journal-aas-current-custom.csl
node test.cjs
```

Run in this directory. Sources/locales and the CSL 1.0.2 schema are included. `package-lock.json` pins citeproc-js. Tests write `test-results.json`; 28 regression assertions pass, and the separate sorting-compliance check now passes. The test exit code covers regressions, not a claim of complete AAS compliance. See `validation-report.md` for Codex's original expected/actual output and requirements matrix; it predates the revision below.

## Revisions

- **2026-11-11, Claude Code (Opus 5.5):** reviewed against journals.aas.org/references and revised the CSL: et-al-last bibliography sorting; arXiv ID (`number`) shown for preprints; `in` added to chapters without a series and dropped for series proceedings; no comma before `&` with two editors; default locale en-GB → en-US (`2nd ed.`, not `2nd edn`). The conference fixture expectation in `test.cjs` was updated to match. Same day, second pass: thesis entries as `Title, PhD thesis, School`; journal abbreviations no longer have periods stripped; added the PSJ title variant and `zotero-fill-journal-abbr.js` (tested against mock Zotero items only); `validate.py` now accepts a style filename argument. Still untested in a running Zotero app.
