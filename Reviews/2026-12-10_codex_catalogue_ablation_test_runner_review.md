# Catalogue ablation test notebook verification

Authoring agent/tool: Codex primary assistant  
Model / reasoning effort: unknown / unknown  
Date: 10 December 2026 (Asia/Singapore)  
Source chat/session: 01a25fe3-c895-7331-be20-3bddc8debd0f  
Contributors and roles: GPT-6.1 Terra (`gpt-6.1-terra`, reasoning effort unknown) implemented the test package and its synthetic check. Codex primary supervised the implementation, reviewed the artifacts and wrote and ran separate verification code.  
Independence: The numerical and data checks were written independently of Terra's implementation. This is a supervising implementation review.  
Attribution evidence: Current chat, explicit agent configuration, implementation and execution records.  
Revision history: 10 December 2026, Codex, initial review.

## Cohort and training inputs

I independently intersected the catalogue rows used by the December 1 scorer with the eligible sample-B IDs in the corresponding image exports. I compared the resulting IDs, targets, components, sky positions, and all 14 predictor columns with the delivered input package, aligning rows by clump ID. Each training and validation table and each classification training-fold CSV matched the December 9 ZIP member byte for byte.

| Task | Label version | Training rows | Validation rows | Test rows | Test sky blocks | Test components |
|---|---|---:|---:|---:|---:|---:|
| Presence | v3.2 | 10,302 | 1,809 | 2,473 | 107 | 2,402 |
| Binary class | v3.2 | 2,199 | 436 | 648 | 98 | 628 |
| Mean class | v3.1 | 2,199 | 436 | 648 | 98 | 628 |

For each task, the test partition shared zero IDs and zero components with either development partition. The counts matter here because the unrestricted December 1 catalogue inputs have four additional presence rows and one additional row for each class task.

## Independent numerical check

I generated a separate synthetic dataset with clustered rows, shuffled fold-file order, informative predictors, and both observed and missing 70 µm fluxes. I fitted the December 9 implementations on those rows to obtain independent validation targets and test scores for all 500 combinations of task, model, feature set and seed. I then exercised the test notebook with a synthetic input package, substituting the fixture's hash and temporary directory, and emulating Colab's upload and download. This used actual LightGBM 4.6.0, scikit-learn estimators, the complete feature grid, and 2,000 bootstrap draws.

Every synthetic test log loss or RMSE agreed with its independently fitted reference to within 10⁻¹². A separate calculation from the exported predictions recovered the two endpoints for all 64 group-drop intervals (32 model–task–group combinations under each of two resampling schemes) to within 10⁻¹². This checks the sign of the contrast, paired sampling, use of spatial groups, and order of seed averaging. The full synthetic run exercised model save/load, including the LightGBM wrapper.

## Scope

The real-data checks covered packaging and integrity. Real ablation test scoring is reserved for the user's Colab execution. The historical test partition was assessed on 1 December. The December 10 analysis estimates how predictive performance on that partition changes when features are removed, conditional on the fitted models. It is a post-test follow-up. No hosted Colab runtime was used for this review.

The final notebook and input ZIP have SHA-256 digests `23fae5da3eda7f774771eb338ff6ddc5d5bb1ed9303a03a327fcdeef53f1fd0b` and `302ea4d0eb13553ea9ec8c14259762f0a2479ebcd9ccdbef738b860afeb789ac`, respectively. All 11 vendored helper modules matched their December 9 sources byte for byte. The synthetic notebook execution reached the final download cell. The archive's completion receipt and seed-42 and mean-of-seed metric tables checked out. In a separate failure-path check, changing one expected linear C caused the worker to reject the run after validation with no test files available and no test predictions produced.
