# Cell D binary-class accuracy across validation and test sky regions

Authoring agent/tool: OpenAI Codex, primary assistant  
Model / reasoning effort: unknown / unknown  
Date: 21 November 2026 (Asia/Singapore)  
Source chat/session: `01a1fe55-1a27-7b13-8c60-331acc769fba`  
Contributors and roles: The user posed the class-balance question. Codex calculated the decomposition from saved predictions and wrote this report.  
Independence: Implementation author reviewing its own neural-network evaluation and comparing it with frozen tree predictions.  
Attribution evidence: Current chat and calculation/write records.  
Revision history: 21 November 2026, Codex, initial report.

**The share of class 1 rose by 10.49 percentage points between sky regions.** Holding validation performance within each class fixed, that shift accounts for 29% to 50% of the observed accuracy drop across the four classifiers. In every model, true class 0 clumps were also harder to classify correctly in the test region.

## Sample and target

The comparison uses the Cell D binary classifiers, the same 14 predictors, and the 0-arcmin training buffer. Among eligible clumps with accepted Class I/II candidates, binary class 1 means the mean candidate class is above 1.5. A tie belongs to class 0. Each clump contributes once. [Benchmark target and filters](../Runs/2026-11-21_week9_maruccia/README.md) · [Spatial partition definitions](../Runs/2026-11-15_spatial_datasets_v1/README.md)

| Split | Galactic longitude | Class 0 | Class 1 | Total | Class 1 share |
|---|---|---:|---:|---:|---:|
| Validation | 10° ≤ ℓ < 17° | 297 | 140 | 437 | 32.04% |
| Test | 47° ≤ ℓ ≤ 60° | 373 | 276 | 649 | 42.53% |

## Accuracy with the class mix held fixed

The third column estimates how accurate each model would be under the test class proportions if it retained its validation recall for each class. Drops are positive percentage-point differences, calculated before rounding.

| Model | Validation accuracy | Expected at test mix | Test accuracy | Drop from class mix | Remaining drop | Share of total drop from mix |
|---|---:|---:|---:|---:|---:|---:|
| Linear (logistic regression) | 72.08% | 68.23% | 59.01% | 3.85 | 9.22 | 29.5% |
| Neural network | 72.92% | 68.17% | 60.76% | 4.75 | 7.41 | 39.1% |
| Random forest | 73.46% | 67.96% | 62.56% | 5.49 | 5.40 | 50.4% |
| LightGBM | 75.29% | 70.61% | 64.25% | 4.67 | 6.36 | 42.4% |

| Model | Class 0 recall, validation → test | Class 1 recall, validation → test |
|---|---:|---:|
| Linear | 83.84% → 60.32% | 47.14% → 57.25% |
| Neural network | 87.43% → 61.66% | 42.14% → 59.54% |
| Random forest | 90.24% → 69.97% | 37.86% → 52.54% |
| LightGBM | 89.56% → 68.36% | 45.00% → 58.70% |

Every model assigned class 1 more often within both observed classes on test. Class 1 recall rose, but the loss of class 0 recall outweighed that gain. The table describes prediction errors in these two observed regions. Establishing a physical or observational cause for the remaining difference would require additional evidence.

## Reproducing the decomposition

For each split and class, divide the number correctly classified by the number observed in that class to get its recall. For the linear and neural classifiers, assign class 1 when its probability exceeds 0.5. Use each tree classifier’s saved predicted label. For the neural network, calculate the metrics separately for seeds 42, 17 and 103 and average them. [Validation predictions](../Runs/2026-11-21_cell_D_neural/classification_validation.csv) · [Test predictions](../Runs/2026-11-21_cell_D_neural/classification_test.csv) · [Frozen tree labels](../Runs/2026-11-21_week9_maruccia/cell_D_frozen_test_v1/) · [Evaluation code](../Runs/2026-11-21_cell_D_neural/evaluate.py)

Write the validation recalls as r₀ and r₁. Expected accuracy at the test mix is (373 × r₀ + 276 × r₁) / 649. Subtract this value from observed validation accuracy to obtain the class-mix contribution. Subtract observed test accuracy from the expected value to obtain the remaining contribution. The reported shares use validation recalls as the reference. A decomposition using test recalls as its reference can allocate the total drop differently.
