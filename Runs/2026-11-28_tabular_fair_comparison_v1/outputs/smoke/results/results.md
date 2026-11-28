# Tabular fair comparison: results (validation only)

## Sample B, presence, seed42 (full 14-feature set; 1806 validation clumps)

| model | log_loss | average_precision | roc_auc | brier | accuracy | macro_f1 | log_loss_sklearn_eps |
|---|---|---|---|---|---|---|---|
| linear L2, with missingness indicators | 0.4890 | 0.4771 | 0.7298 | 0.1582 | 0.7785 | 0.6126 | 0.4890 |
| linear L2, no missingness indicators | 0.4909 | 0.4771 | 0.7278 | 0.1585 | 0.7846 | 0.6246 | 0.4909 |
| random forest, frozen (macro_f1@0.5-selected) | 0.5421 | 0.4311 | 0.7122 | 0.1661 | 0.7685 | 0.6021 | 0.5438 |
| random forest, log_loss-optimal | 0.4900 | 0.4682 | 0.7341 | 0.1596 | 0.7658 | 0.5721 | 0.4900 |
| constant (shared-train rate) | 0.5549 | 0.2414 | 0.5000 | 0.1839 | 0.7586 | 0.4314 | 0.5549 |
| brightness-only control | 0.4702 | 0.5342 | 0.7546 | 0.1516 | 0.7852 | 0.6081 | 0.4702 |
| ResNet-18 field+target (image probe) | 0.4833 | 0.4830 | 0.7447 | 0.1572 | 0.7757 | 0.5776 | 0.4833 |
| ConvNeXt-Tiny field+target (image probe) | 0.4776 | 0.4921 | 0.7504 | 0.1559 | 0.7763 | 0.5897 | 0.4776 |

## Sample B, presence, mean3 (full 14-feature set; 1806 validation clumps)

| model | log_loss | average_precision | roc_auc | brier | accuracy | macro_f1 | log_loss_sklearn_eps |
|---|---|---|---|---|---|---|---|
| linear L2, with missingness indicators | 0.4890 | 0.4771 | 0.7298 | 0.1582 | 0.7785 | 0.6126 | 0.4890 |
| linear L2, no missingness indicators | 0.4909 | 0.4771 | 0.7278 | 0.1585 | 0.7846 | 0.6246 | 0.4909 |
| random forest, frozen (macro_f1@0.5-selected) | 0.5183 | 0.4378 | 0.7151 | 0.1652 | 0.7665 | 0.6011 | 0.5188 |
| random forest, log_loss-optimal | 0.4895 | 0.4670 | 0.7355 | 0.1594 | 0.7676 | 0.5781 | 0.4895 |
| constant (shared-train rate) | 0.5549 | 0.2414 | 0.5000 | 0.1839 | 0.7586 | 0.4314 | 0.5549 |
| brightness-only control | 0.4702 | 0.5342 | 0.7546 | 0.1516 | 0.7852 | 0.6081 | 0.4702 |
| ResNet-18 field+target (image probe) | 0.4833 | 0.4830 | 0.7447 | 0.1572 | 0.7757 | 0.5776 | 0.4833 |
| ConvNeXt-Tiny field+target (image probe) | 0.4776 | 0.4921 | 0.7504 | 0.1559 | 0.7763 | 0.5897 | 0.4776 |

Secondary (NOT the comparison): the image probe's saved predictions, fitted on the probe's own training clumps, restricted to the same 1806 validation clumps, sample B, presence

| label | log_loss | average_precision | roc_auc | brier | accuracy | macro_f1 | log_loss_sklearn_eps |
|---|---|---|---|---|---|---|---|
| ResNet-18 field+target (image probe) | 0.4827 | 0.4849 | 0.7462 | 0.1570 | 0.7730 | 0.5717 | 0.4827 |
| ConvNeXt-Tiny field+target (image probe) | 0.4770 | 0.4934 | 0.7512 | 0.1558 | 0.7774 | 0.5883 | 0.4770 |
| brightness-only control | 0.4705 | 0.5330 | 0.7542 | 0.1517 | 0.7846 | 0.6065 | 0.4705 |
| constant (probe's own training rate) | 0.5552 | 0.2414 | 0.5000 | 0.1840 | 0.7586 | 0.4314 | 0.5552 |

