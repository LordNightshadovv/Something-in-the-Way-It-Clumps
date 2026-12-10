# Verification of the image–catalogue fusion test notebook

```text
Authoring agent/tool: Codex
Model / reasoning effort: exact primary identifier unknown / unknown
Date: 2026-12-10 (Asia/Singapore)
Source chat/session: 01a25fe5-cde0-7a33-a7b9-3554f9c64619
Contributors and roles: GPT-6.1 Terra (Codex subagent /root/terra, gpt-6.1-terra configured with high reasoning) implemented and revised the notebook, bundle builder, inference code and endpoint tests. Codex primary specified the deliverable, returned corrections, wrote independent verification harnesses, executed the final validation notebook and authored this review.
Independence: Separate verification by the supervising agent in the same session as the implementing agent. Internal implementation review.
Attribution evidence: Current chat, spawn configuration, source files and execution/write records.
Revision history: 2026-12-10, Codex primary, initial verification.
```

**Ready for the requested Colab run.** The notebook passed its full validation workflow on CPU. The real test evaluation is reserved for the user’s Colab run. Comparisons use the same clumps within each task. The catalogue arm uses the exact LightGBM prediction files from the previous evaluation. This is a post-test development round on the partition previously scored on 1 December.

## Independent checks

- Validated the 16-cell notebook against the Jupyter schema. Executed every code cell in order with the validation-only switch, the pinned official ConvNeXt-Tiny weights, and local equivalents of the Colab paths and upload, display and download interfaces. The final cell produced the [validation results archive](../Runs/2026-12-10_fusion_test_colab/outputs/validation_dry_run.zip), including row predictions, scores, seed summaries, paired intervals, plots and settings. The real Colab browser and CUDA execution remain untested.
- Checked all 7,680 embedding coordinates on each of twelve real validation cutouts. The notebook’s maximum absolute difference from the archived embedding was 1.51e-5 or smaller. A second extraction through the original image-probe implementation, using batches of three, agreed within 1.54e-5.
- Replayed all 24 trained heads on 1,809 presence and 436 class validation clumps, matched rows to their original run by clump ID, and checked all three catalogue reference vectors. Independently compared the notebook’s scores with the archived scores. The largest absolute primary-score differences were 5.64e-8 for presence log loss, 9.23e-8 for binary-class log loss and 1.34e-7 for clipped mean-class RMSE.
- Checked the 30 pairs of interval endpoints from the validation CSVs against an independent calculation from archived predictions. The check grouped row losses by sky block before applying the shared multinomial draws. All endpoints agreed within 2e-6. There were 49 presence blocks and 44 class blocks.
- Compared ten held-out source-file digests against the December 1 freeze. Separately reconstructed the eligible image and catalogue ID intersections (2,473 presence, 648 binary class, 648 mean class). Confirmed that the source image index carries upstream cutout row numbers and that the notebook uses positions in the exported array. Checkpoint replay, endpoint handling, and cohort joins received corrections during review.
- Exercised the test branch on synthetic IDs and outcomes with independently shuffled catalogue, reference and label rows, noncontiguous original row numbers, and repeated validation cutouts. Three distinct cutouts were passed through the real extractor and their embeddings reused for the synthetic duplicates. Verified the validation prerequisite, the resulting export positions, all three prediction tables and finite paired differences. No real held-out fusion scores were computed. All four probability endpoint and invalid-input regression checks passed.

## Reviewed files

| Artifact | SHA-256 |
|---|---|
| [Colab notebook](../Runs/2026-12-10_fusion_test_colab/Fusion_heldout_inference.ipynb) | `f18c205fa4888094450e105b6e259306eeb7449ff8d8a82287183205c8de0f6d` |
| [Companion inputs](../Runs/2026-12-10_fusion_test_colab/fusion_test_inputs.zip) | `d2f71d7de44b98934fcea9413ec5fe20c92c8ce336ededf701d5b41c48bddc1a` |
| Validation dry-run archive | `3f067896c9f3be0b4f04b2c4edd43d153598e4cf95ec6c66815058b6af1afc78` |
