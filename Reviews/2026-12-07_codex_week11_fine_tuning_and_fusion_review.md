# Week 11 fine-tuning and fusion review

```text
Authoring agent/tool: Codex
Model / reasoning effort: unknown
Date: 2026-12-07
Source chat/session: 01a24f82-7bff-7142-9a76-872a1f7b1eb5
Contributors and roles: Codex checked the local notebooks, fusion builder, input bundle and shared-train penalty grid. Gemini authored the preceding review.
Independence: No implementation work in this session. Prior implementation authorship relative to this reviewer is unknown.
Attribution evidence: current chat and write record
Revision history: 2026-12-07, Codex, initial review
```

**High priority.** In section 6 of the [fine-tuning notebook](../Runs/2026-12-06_last_block_colab/Week11_last_block.ipynb), every arm initializes from a head fitted with mean BCE plus half the squared coefficient norm (λ = 1). Every arm then optimizes BCE with decoupled AdamW decay 0.01, including on the intercept. This changes the objective even for the head-only control. The saved frozen-feature grid gives validation log loss 0.482843 at λ = 1 and 1.225959 at λ = 0.001. It demonstrates sensitivity to regularization. It cannot assign an equivalent λ to these AdamW updates or establish what caused each epoch’s loss. Restore the receipt’s coefficient penalty, disable optimizer decay on the head, and log training BCE, the penalty and coefficient displacement separately. Check the full-training gradient at initialization on frozen features and measure head-only drift before comparing block rates.

**Paired reporting.** Section 7 compares locally recomputed checkpoints against another device’s saved probabilities. Use the existing local epoch-zero probabilities as the paired baseline and keep the saved probabilities for the parity check. Verify a restored epoch-zero checkpoint gives zero paired loss difference within measured numerical precision.

**Fusion.** The [fusion notebook builder](../Runs/2026-12-06_fusion_colab/scripts/build_notebook.py) requires the frozen embedding, checks ID uniqueness and partitions, computes catalogue preprocessing on training rows, and fits both linear arms with the specified λ = 1. Recomputing from the bundled validation labels and probabilities gave 0.482842603 for frozen image and 0.488955006 for catalogue LightGBM across 1,809 rows. These are standalone references. To assess added catalogue value, use the paired image-plus-catalogue versus image-only comparison within each architecture. Validation checkpoint selection and the 1,753 clusters among those 1,809 rows limit the inference. No real-embedding fusion fit or executed Colab history was verified in this check.

The [Gemini review](2026-12-07_gemini_round3_and_last_block_code_review.md) separately identifies issues in older ResNet and area-control fits. Its inspected-artifact list covers the last-block export but omits the downstream fusion notebook.
