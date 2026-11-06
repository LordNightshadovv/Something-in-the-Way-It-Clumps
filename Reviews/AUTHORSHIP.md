# Review authorship register and convention

Author: Codex, primary assistant in chat `01a17183-8ed1-70e0-b975-9af6951cb71d`.
Model / reasoning effort: exact primary-model identifier and effort not verified.
Created: 25 October 2026 (Asia/Singapore).
Scope: authorship metadata only; not a scientific review or endorsement.

## Required block for new reviews

```text
Authoring agent/tool:
Model / reasoning effort: [verified identifier, or unknown]
Date:
Source chat/session:
Contributors and roles:
Independence: [independent reviewer, implementation author reviewing own work, or unknown]
Attribution evidence: [current chat, saved write record, explicit document credit, or unknown]
Revision history: [date, editor, substantive change; retain original author]
```

Distinguish writing a review from executing its checks, editing its prose, and contributing arguments. A discussion with two agents is not automatically a jointly authored document. Agreement between agents is not independent scientific validation.

## Attribution checked on 25 October 2026

This is a partial register. Unknown does not mean unauthored, and a document's self-credit is not an independently recovered creation record. No model identity is inferred from a product name.

| Artifact | Attribution | Evidence and limit |
|---|---|---|
| [October 22 debate synthesis](2026-10-22_codex_claude_matching_debate.md) | Codex wrote the synthesis; Claude contributed debate arguments | Confirmed saved Codex write record: session `01a12a1d-5180-7f52-93a1-1a85e9484fe1`, tool-call record at JSONL line 294, completed command at 295; later addition at 318–319. Exact model not verified. |
| [October 10 preprocessing review](2026-10-10_preprocessing_pipeline_review.md) | Claude Opus 5.5 review; two Claude Sonnet 5.5 subagents, extra-high effort, verification roles | Explicit credit in document line 8 and production explanation near its end. Self-declared attribution; original creation log not inspected. |
| [October 22 Claude policy review](2026-10-22_matching_policy_claude_review.md) | Claude; exact model unknown | Explicit title credit; original creation log not inspected. |
| [October 22 Claude conclusions](2026-10-22_claude_matching_debate_conclusions.md) | Claude; exact model unknown | Explicit title and opening paragraphs distinguish this from Codex's separate synthesis. |
| [October 25 independent YSO policy](2026-10-25_claude_yso_class_independent_policy.md) | Claude; exact model unknown | Explicit title; independence is claimed by the document, not independently established here. |
| [October 22 matching and exception review](2026-10-22_codex_matching_and_exception_policy_review.md) | Codex; exact model unverified | Saved Codex write record: session `01a12a1d-5180-7f52-93a1-1a85e9484fe1` (file in `rollout-2026-10-13T23-16-50-…jsonl`, line 1874, 2026-10-22 13:11Z), `cat >` heredoc. Rebuilt on 25 Oct 2026 from that record after an accidental overwrite; SHA-256 matches the freeze hash. Renamed with author prefix 25 Oct 2026. |
| [October 22 matching code walkthrough](2026-10-22_claude_matching_code_walkthrough.md) | Claude Opus 5.5 | Saved Claude Code write record: session `66f43f79-42ae-4882-b1de-bd5eb11bcba2`, `Write` at 2026-10-22 13:50:30Z, model `claude-opus-5-5`. Supersedes the earlier "not yet verified" entry. Renamed 25 Oct 2026. |
| [October 12 completion audit](2026-10-12_week1_to_week4_completion_audit.md) | Not yet verified | No explicit author in inspected opening. |
| [PA convention report](2026-10-11_pa_convention_resolution/PA_convention_report.md) | Not yet verified | No verified author record examined in this check. |
| [Current YSO policy](../Policies/yso_classification_policy_v1.md) | Codex primary assistant wrote policy and reviewed implementation; GPT-6 Luna, high effort, implemented classifier/tests and wrote run documentation | Direct evidence in current chat `01a17183-8ed1-70e0-b975-9af6951cb71d`; subagent `/root/yso_implementation`, requested model `gpt-6-luna`, reasoning `high`. Primary exact model unknown. This was internal implementation review, not an independent external review. |
| [Positional policies v1](2026-10-22_claude_positional_crossmatch_policies.md) | Claude Opus 5.5 (written in full; later Claude edits only found) | Saved Claude write record: session `66f43f79-…`, `Write` of `Policies/positional_crossmatch_policies.md` at 2026-10-22 14:24:52Z; Reviews copy made by `cp`. No Codex edits found in the logs checked. Renamed 25 Oct 2026. |
| [Positional policies v2](2026-10-22_codex_positional_crossmatch_policies_v2.md) | Codex (derived from v1; later edits 24 Oct); Claude edited | Codex script write at 2026-10-22 15:25Z, session `01a12a1d-…`. Claude edits on 23 Oct 2026 (01:32Z, 16:17Z). Authorship note added at top of master and copy 25 Oct 2026; provenance record updated. |

The manual-review packages have not received a complete author/editor audit here. Do not extend the attribution above to every file under `Reviews/`.

## Saved record locator

The confirmed October 22 synthesis write was checked in:

`/Users/vold/.codex/sessions/2026/10/22/rollout-2026-10-22T21-54-09-01a12a1d-5180-7f52-93a1-1a85e9484fe1_01a163e4-0032-7171-b5a3-1c5a9bfdedad.jsonl`

This register preserves legacy document bytes. Add headers to historical documents only when attribution is supported and their hash/provenance implications have been handled.

## 25 October 2026 follow-up: filename attribution

At the user's request, searched memory pointers, exact filenames/titles in saved October sessions, and archived sessions for the four uncredited reviews above. Confirmed one additional original Codex write; reading or mentioning another file was not treated as authorship. The completion audit, matching code walkthrough and PA report remain unverified and retain their names.

- Renamed `2026-10-22_matching_and_exception_policy_review.md` to `2026-10-22_codex_matching_and_exception_policy_review.md`.
- The old path is a relative compatibility symlink, not a second document. Historical references and hash manifests still resolve to exactly the same bytes.
- Original creation evidence: `/Users/vold/.codex/sessions/2026/10/13/rollout-2026-10-13T23-16-50-01a12a1d-5180-7f52-93a1-1a85e9484fe1_01a135d6-77df-70a3-950e-c06c1d3bbac3.jsonl`, line 1874 (`cat >` creation), line 1875 (completed, exit 0, 121 lines), line 1877 (tool result).
- Unchanged content SHA-256: `afa1688f5f9068221f0b991185ea25fdd990ff4ed101a6c19318ff7ce1033c4d`.
- Metadata editor: Codex in current chat `01a17183-8ed1-70e0-b975-9af6951cb71d`; no scientific content edited.

## 25 October 2026 follow-up: Claude-side check and renames

Added by Claude Sonnet 5.5 (this chat's assistant), after checking saved Claude Code transcripts in `~/.claude/projects/…/` (models read from each log's `model` field).

- Agreement with the Codex entry above: the matching and exception review is Codex-authored (Claude's logs show it only as an input file).
- Correction to the entry above: the matching code walkthrough has a Claude write record (session `66f43f79-42ae-4882-b1de-bd5eb11bcba2`, `Write` at 2026-10-22 13:50:30Z, `claude-opus-5-5`). Renamed to `2026-10-22_claude_matching_code_walkthrough.md`; bytes unchanged. No compatibility symlink was created for the old name.
- Positional policies: v1 Claude-authored, renamed `…_claude_positional_crossmatch_policies.md` (Reviews copy; `Policies/` master keeps its name). v2 Codex-authored with Claude edits, renamed `…_codex_positional_crossmatch_policies_v2.md`, with an authorship note added at the top of both copies (kept byte-identical).
- Text references to the renamed paths were updated in the two policy files, the Claude policy review, the provenance script, and this register. `Runs/2026-10-22_g3_matching_policy_validation_v1/provenance_hashes.json` entries were updated with `renamed_from` and, where bytes changed, `sha256_at_freeze`. The recorded v2 freeze hash had already been stale before today's edit.
- Incident: while renaming, a `mv` overwrote the matching and exception review with the compatibility symlink. The document was rebuilt from the Codex heredoc in the session log; the SHA-256 matches `afa1688f…` above, and the symlink was re-created.
- Still unverified (no write record found in either tool's logs): the October 12 completion audit and the PA convention report.

## 25 October 2026: Codex YSO review and desktop debate

- [YSO review and Claude debate synthesis](2026-10-25_codex_yso_review_and_claude_debate.md): authored by Codex in chat `01a16c36-b8b1-7cf2-8733-b6c3d32c9012`; exact model/reasoning unknown. Separate review chat from implementation. Codex reran 19 unit tests and three synthetic probes. Claude contributed two observed desktop debate replies; UI displayed Opus 5.5 Medium. This does not establish the original Claude review's model. No scientific policy or pipeline changes were made. Evidence: current write record and Computer Use conversation readback.

## 2 November 2026: Evo-Stats implementation review

- [Evo-Stats implementation and scientific comparison](2026-11-02_codex_evo_stats_review.md): authored by Codex primary assistant in chat `01a19cc2-af92-7d00-9f00-450f249f2c6c`; exact primary model/reasoning unknown. The primary assistant inspected the published definitions and existing pipeline, directed implementation, reviewed code and authored the synthesis. Implementation and test author: Codex subagent `/root/evo_implementation`; upstream diagnostic implementation/execution: Codex subagent `/root/evo_diagnostics`. Both subagents were explicitly configured as `gpt-6-luna`, reasoning `xhigh`, per the user's request. This is internal implementation review, not independent scientific validation. Evidence: current chat, explicit spawn configurations and write records. Earlier reviews and frozen run bytes were not changed for attribution.
