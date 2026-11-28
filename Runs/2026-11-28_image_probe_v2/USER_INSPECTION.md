# How to inspect the image-cutout contact sheets before any test unlock

Authoring agent/tool: Claude Code, desktop app (Code tab), Claude Sonnet subagent spawned by the primary assistant.
Model / reasoning effort: claude-sonnet-5-5 (as stated in the subagent's environment) / requested xhigh by the supervisor; the effective setting was not verified.
Date: 2026-11-28.
Source chat/session: 370456ee-1698-4ac0-bca7-58d32681e106 (parent session).
Contributors and roles: Claude Sonnet subagent wrote this guide from `Policies/image_cutout_policy_v1.md` section 10, the dataset run README and `scripts/make_sheets_v2.py`; the supervisor (primary assistant) specified the task. The guide asks the user to do the inspection; nobody has done it yet.
Independence: instructions written by the same agent that built the rest of this run; not an independent review and not a scoring of any image. The subagent did NOT open any contact-sheet image.
Attribution evidence: current session and spawn brief; write records of this session.
Revision history: 2026-11-28, Claude Sonnet subagent: initial version.

## Why this is needed

Three gates stand between the validation results and any use of the held-out sky (`l >= 47 deg`): the independent 64-clump recomputation (policy section 10), the by-eye scoring of the contact sheets (policy section 10, **this guide**), and the field-recognition check (policy section 9; run in this directory, see `outputs/field_recognition_gate.md`). Image probe v1 ran before any of them. The dataset run's README says the by-eye pass so far is only the first impression of the agent that built the sheets, made without labels, and that **you have not looked at the sheets**. The formal scoring (pass, question or fail, with a reason, labels hidden in the first pass) is yours to do, or to delegate on purpose. This run does not do the independent 64-clump recomputation either (it is not part of this remediation phase).

## What to open

All files are in `Runs/2026-11-27_image_cutouts_v2/outputs/sheets/` (built by `Runs/2026-11-27_image_cutouts_v2/scripts/make_sheets_v2.py`; train and validation clumps only, **no held-out clump is on any sheet**):

| files | content |
|---|---|
| `rep_page_01.png` ... `rep_page_12.png` | 100 randomly drawn representative clumps of sample B (seed 20261127), stratified by section x longitude bin x cell-D label group (training bins 17-24.5, 24.5-32, 32-39.5, 39.5-47 deg; validation bins 10-13.5, 13.5-17 deg; groups presence 0, binary class 0, binary class 1) |
| `flag_page_01.png` ... `flag_page_16.png` | the 141 train / validation clumps carrying an information-bearing flag (extreme brightness, more than 5% of a band filled, insufficient background, or a failed automatic check) that are not already on a representative page |
| `sheets_summary.json` | how the cells were drawn |
| `KEY_unblinded.csv`, `KEY_README.txt` | sheet row to clump id, sample membership, **labels** and flags. **Do not open these before the first pass is finished.** |

Each sheet row shows one clump: five band panels (70 and 160 um with the stored background subtracted; 250, 350 and 500 um as stored, with an asinh stretch chosen per panel; invalid pixels cyan) and a sixth panel with the background-eligible pixels, the ellipses and the invalid pixels. A row is identified only by its row number and clump id.

## First pass (labels hidden): score every row

For each row write **pass**, **question** or **fail** and, for question or fail, one line of reason. Criteria:

1. **Centre and target.** The ellipse sits on compact emission in the SPIRE panels (250 to 500 um). Fail if the field is empty, the emission is clearly off-centre, or the ellipse is on nothing.
2. **Orientation.** Where the emission is elongated, the ellipse is elongated the same way (a flipped or rotated ellipse is a fail).
3. **Same field in all bands.** The five panels show the same patch of sky (no band visibly shifted or mirrored relative to the others).
4. **Invalid pixels (cyan).** Small corner patches: pass, note the size. A patch that covers the target, a large part of the ellipse or most of one band: question or fail.
5. **Seams and steps.** Straight edges, steps in the background level or a change of texture across the image (a tile or map boundary inside the field): question, fail if it crosses the target.
6. **Background panel.** The pixels used for the background (sixth panel) avoid the target and the neighbouring sources; emission inside the background pixels is a question.
7. **Neighbouring parents.** Other ellipses in the field sit on other sources, not on the same emission.
8. **70 and 160 um.** Panels dominated by noise after the subtraction are expected (the stretch exaggerates them) and are not a fail by themselves; artefacts (stripes, ringing) are a question.

Use a plain table, one line per row, for example:

```text
sheet,row,clump_id,score,reason
rep_page_03,5,12345,pass,
rep_page_03,6,12399,question,cyan patch about a quarter of the 500 um panel at the lower left
flag_page_02,2,7841,fail,NaN patch over the ellipse in 250 and 350 um
```

## Field-recognition look (still labels hidden)

The numerical check is in `outputs/field_recognition_gate.md`. By eye, while you go through the pages, note anything that would let a model tell the source map apart **without looking at the clump**: a characteristic texture or stripe pattern in the SPIRE panels that repeats within a longitude region and differs between regions, seams, unusually smooth or unusually noisy backgrounds that come in runs of neighbouring rows. Write these down as general remarks (no clump needed). The sheets cannot show the absolute background level (each panel has its own stretch); that shift is measured numerically in `outputs/z_bkg_table.md`.

## Second pass (labels allowed)

After the last page of the first pass:

1. Open `KEY_unblinded.csv` and look up the label group, longitude bin and flags of every **question** and **fail**.
2. Check whether the failures cluster in one label group (presence 0, binary class 0, binary class 1), one longitude bin or one flag. A failure type that goes with the label is a leakage risk for any image model and must be reported before anything else is run; a failure type that goes with longitude is a field-recognition risk.
3. Tell the assistant: the table, the counts of pass / question / fail, any clustering, and which failures you consider reason to exclude clumps or change the dataset (the dataset is frozen; only a dated amendment can change it).

## Before any test unlock

The held-out sky stays untouched until **all** of the following are true: the scoring above is done and its consequences are settled; the independent 64-clump recomputation of policy section 10 (code that does not import the builder; clumps near l = 30 deg and near map edges) has been done; the Phase 2 validation results of this run (normalisation side by side, fairness fixes, cluster intervals, buffer sensitivity) have been rerun on the GPU machine and reviewed by you; and a separate dated freeze fixes the configuration and states that the test evaluation is allowed. No script of this run can open a held-out partition (`tests/test_discipline_static.py`).
