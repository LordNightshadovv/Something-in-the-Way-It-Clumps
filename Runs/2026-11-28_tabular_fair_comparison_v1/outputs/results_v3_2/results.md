# Tabular fair comparison: results (validation only)

Label version: **v3.2** (presence policy v3.2 (assembly v3)); assembly summary sha256 `b6cb1d743e80301b766770a11f5e2558fe463103ef9a6b492710748bae4099df`, membership sha256 `bd635f81203e5a465dbd6db8da6a4b1422085af2c96f08605997b99da51937bf`, bundle manifest sha256 `26e749435eefedd686761ebf9aa7dd92e389b682829f03227a18b04495164f79`.

The image comparators of the catalogue re-run (constant, brightness-only, ResNet-18, ConvNeXt-Tiny) are ROUND-2 outputs fitted and scored with v3.1 labels. Under v3.2 the cohort has more clumps: B/presence validation 1809 instead of 1806; A/presence validation 1790 instead of 1787. Their rows are scored on the clumps common to both cohorts (the added ones are all presence-positive) and their `n` says so; the tables `*_round2_intersection` rescore the tabular models (and any external comparator) on exactly those clumps.

## Sample B, presence, seed42 (full 14-feature set; 1809 validation clumps; round-2 image rows on 1806)

| model | log_loss | average_precision | roc_auc | brier | accuracy | macro_f1 | log_loss_sklearn_eps |
|---|---|---|---|---|---|---|---|
| LightGBM, frozen (macro_f1@0.5-selected) | 0.7497 | 0.4010 | 0.6717 | 0.1997 | 0.7507 | 0.6069 | 0.7497 |
| LightGBM, log_loss-optimal | 0.4890 | 0.4744 | 0.7382 | 0.1594 | 0.7706 | 0.5871 | 0.4890 |
| linear L2, with missingness indicators | 0.4904 | 0.4785 | 0.7295 | 0.1587 | 0.7761 | 0.6123 | 0.4904 |
| linear L2, no missingness indicators | 0.4922 | 0.4781 | 0.7273 | 0.1590 | 0.7850 | 0.6276 | 0.4922 |
| random forest, frozen (macro_f1@0.5-selected) | 0.5224 | 0.4405 | 0.7151 | 0.1660 | 0.7629 | 0.5943 | 0.5233 |
| random forest, log_loss-optimal | 0.4911 | 0.4699 | 0.7348 | 0.1600 | 0.7689 | 0.5802 | 0.4911 |
| constant (shared-train rate) | 0.5549 | 0.2414 | 0.5000 | 0.1839 | 0.7586 | 0.4314 | 0.5549 |
| brightness-only control | 0.4702 | 0.5342 | 0.7546 | 0.1516 | 0.7852 | 0.6081 | 0.4702 |
| ResNet-18 field+target (image probe) | 0.4833 | 0.4830 | 0.7447 | 0.1572 | 0.7757 | 0.5776 | 0.4833 |
| ConvNeXt-Tiny field+target (image probe) | 0.4776 | 0.4921 | 0.7504 | 0.1559 | 0.7763 | 0.5897 | 0.4776 |

## Sample B, presence, seed42: like for like on the 1806 clumps common to the v3.2 cohort and the round-2 image outputs (tabular models rescored on them)

| model | log_loss | average_precision | roc_auc | brier | accuracy | macro_f1 | log_loss_sklearn_eps |
|---|---|---|---|---|---|---|---|
| LightGBM, frozen (macro_f1@0.5-selected) | 0.7454 | 0.3982 | 0.6729 | 0.1989 | 0.7514 | 0.6069 | 0.7454 |
| LightGBM, log_loss-optimal | 0.4878 | 0.4727 | 0.7383 | 0.1590 | 0.7713 | 0.5867 | 0.4878 |
| linear L2, with missingness indicators | 0.4892 | 0.4769 | 0.7298 | 0.1583 | 0.7769 | 0.6121 | 0.4892 |
| linear L2, no missingness indicators | 0.4911 | 0.4767 | 0.7279 | 0.1586 | 0.7857 | 0.6275 | 0.4911 |
| random forest, frozen (macro_f1@0.5-selected) | 0.5217 | 0.4379 | 0.7149 | 0.1656 | 0.7636 | 0.5941 | 0.5225 |
| random forest, log_loss-optimal | 0.4901 | 0.4672 | 0.7350 | 0.1596 | 0.7697 | 0.5798 | 0.4901 |
| constant (shared-train rate) | 0.5549 | 0.2414 | 0.5000 | 0.1839 | 0.7586 | 0.4314 | 0.5549 |
| brightness-only control | 0.4702 | 0.5342 | 0.7546 | 0.1516 | 0.7852 | 0.6081 | 0.4702 |
| ResNet-18 field+target (image probe) | 0.4833 | 0.4830 | 0.7447 | 0.1572 | 0.7757 | 0.5776 | 0.4833 |
| ConvNeXt-Tiny field+target (image probe) | 0.4776 | 0.4921 | 0.7504 | 0.1559 | 0.7763 | 0.5897 | 0.4776 |

## Sample B, presence, mean3 (full 14-feature set; 1809 validation clumps; round-2 image rows on 1806)

| model | log_loss | average_precision | roc_auc | brier | accuracy | macro_f1 | log_loss_sklearn_eps |
|---|---|---|---|---|---|---|---|
| LightGBM, frozen (macro_f1@0.5-selected) | 0.7497 | 0.4010 | 0.6717 | 0.1997 | 0.7507 | 0.6069 | 0.7497 |
| LightGBM, log_loss-optimal | 0.4890 | 0.4744 | 0.7382 | 0.1594 | 0.7706 | 0.5871 | 0.4890 |
| linear L2, with missingness indicators | 0.4904 | 0.4785 | 0.7295 | 0.1587 | 0.7761 | 0.6123 | 0.4904 |
| linear L2, no missingness indicators | 0.4922 | 0.4781 | 0.7273 | 0.1590 | 0.7850 | 0.6276 | 0.4922 |
| random forest, frozen (macro_f1@0.5-selected) | 0.5169 | 0.4406 | 0.7158 | 0.1657 | 0.7652 | 0.6021 | 0.5175 |
| random forest, log_loss-optimal | 0.4903 | 0.4697 | 0.7363 | 0.1597 | 0.7695 | 0.5840 | 0.4903 |
| constant (shared-train rate) | 0.5549 | 0.2414 | 0.5000 | 0.1839 | 0.7586 | 0.4314 | 0.5549 |
| brightness-only control | 0.4702 | 0.5342 | 0.7546 | 0.1516 | 0.7852 | 0.6081 | 0.4702 |
| ResNet-18 field+target (image probe) | 0.4833 | 0.4830 | 0.7447 | 0.1572 | 0.7757 | 0.5776 | 0.4833 |
| ConvNeXt-Tiny field+target (image probe) | 0.4776 | 0.4921 | 0.7504 | 0.1559 | 0.7763 | 0.5897 | 0.4776 |

## Sample B, presence, mean3: like for like on the 1806 clumps common to the v3.2 cohort and the round-2 image outputs (tabular models rescored on them)

| model | log_loss | average_precision | roc_auc | brier | accuracy | macro_f1 | log_loss_sklearn_eps |
|---|---|---|---|---|---|---|---|
| LightGBM, frozen (macro_f1@0.5-selected) | 0.7454 | 0.3982 | 0.6729 | 0.1989 | 0.7514 | 0.6069 | 0.7454 |
| LightGBM, log_loss-optimal | 0.4878 | 0.4727 | 0.7383 | 0.1590 | 0.7713 | 0.5867 | 0.4878 |
| linear L2, with missingness indicators | 0.4892 | 0.4769 | 0.7298 | 0.1583 | 0.7769 | 0.6121 | 0.4892 |
| linear L2, no missingness indicators | 0.4911 | 0.4767 | 0.7279 | 0.1586 | 0.7857 | 0.6275 | 0.4911 |
| random forest, frozen (macro_f1@0.5-selected) | 0.5160 | 0.4384 | 0.7158 | 0.1653 | 0.7660 | 0.6019 | 0.5165 |
| random forest, log_loss-optimal | 0.4893 | 0.4672 | 0.7364 | 0.1593 | 0.7702 | 0.5836 | 0.4893 |
| constant (shared-train rate) | 0.5549 | 0.2414 | 0.5000 | 0.1839 | 0.7586 | 0.4314 | 0.5549 |
| brightness-only control | 0.4702 | 0.5342 | 0.7546 | 0.1516 | 0.7852 | 0.6081 | 0.4702 |
| ResNet-18 field+target (image probe) | 0.4833 | 0.4830 | 0.7447 | 0.1572 | 0.7757 | 0.5776 | 0.4833 |
| ConvNeXt-Tiny field+target (image probe) | 0.4776 | 0.4921 | 0.7504 | 0.1559 | 0.7763 | 0.5897 | 0.4776 |

Secondary (NOT the comparison): the image probe's saved predictions, fitted on the probe's own training clumps, restricted to the same 1809 validation clumps, sample B, presence

| label | log_loss | average_precision | roc_auc | brier | accuracy | macro_f1 | log_loss_sklearn_eps |
|---|---|---|---|---|---|---|---|
| ResNet-18 field+target (image probe) | 0.4827 | 0.4849 | 0.7462 | 0.1570 | 0.7730 | 0.5717 | 0.4827 |
| ConvNeXt-Tiny field+target (image probe) | 0.4770 | 0.4934 | 0.7512 | 0.1558 | 0.7774 | 0.5883 | 0.4770 |
| brightness-only control | 0.4705 | 0.5330 | 0.7542 | 0.1517 | 0.7846 | 0.6065 | 0.4705 |
| constant (probe's own training rate) | 0.5552 | 0.2414 | 0.5000 | 0.1840 | 0.7586 | 0.4314 | 0.5552 |

## Sample B, binary_class, seed42 (full 14-feature set; 436 validation clumps; round-2 image rows on 436)

| model | log_loss | average_precision | roc_auc | brier | accuracy | macro_f1 | log_loss_sklearn_eps |
|---|---|---|---|---|---|---|---|
| LightGBM, frozen (macro_f1@0.5-selected) | 0.5615 | 0.5771 | 0.7140 | 0.1881 | 0.7500 | 0.6808 | 0.5615 |
| linear L2, with missingness indicators | 0.5628 | 0.5762 | 0.7259 | 0.1875 | 0.7339 | 0.6699 | 0.5628 |
| linear L2, no missingness indicators | 0.5637 | 0.5968 | 0.7270 | 0.1875 | 0.7317 | 0.6696 | 0.5637 |
| random forest, frozen (macro_f1@0.5-selected) | 0.5677 | 0.5777 | 0.6993 | 0.1909 | 0.7362 | 0.6515 | 0.5677 |
| constant (shared-train rate) | 0.6464 | 0.3188 | 0.5000 | 0.2268 | 0.6812 | 0.4052 | 0.6464 |
| brightness-only control | 0.5462 | 0.6003 | 0.7433 | 0.1813 | 0.7546 | 0.6795 | 0.5462 |
| ResNet-18 field+target (image probe) | 0.5423 | 0.5826 | 0.7450 | 0.1812 | 0.7156 | 0.6297 | 0.5423 |
| ConvNeXt-Tiny field+target (image probe) | 0.5378 | 0.6122 | 0.7487 | 0.1787 | 0.7294 | 0.6625 | 0.5378 |

## Sample B, binary_class, mean3 (full 14-feature set; 436 validation clumps; round-2 image rows on 436)

| model | log_loss | average_precision | roc_auc | brier | accuracy | macro_f1 | log_loss_sklearn_eps |
|---|---|---|---|---|---|---|---|
| LightGBM, frozen (macro_f1@0.5-selected) | 0.5615 | 0.5771 | 0.7140 | 0.1881 | 0.7500 | 0.6808 | 0.5615 |
| linear L2, with missingness indicators | 0.5628 | 0.5762 | 0.7259 | 0.1875 | 0.7339 | 0.6699 | 0.5628 |
| linear L2, no missingness indicators | 0.5637 | 0.5968 | 0.7270 | 0.1875 | 0.7317 | 0.6696 | 0.5637 |
| random forest, frozen (macro_f1@0.5-selected) | 0.5656 | 0.5845 | 0.7043 | 0.1899 | 0.7370 | 0.6507 | 0.5656 |
| constant (shared-train rate) | 0.6464 | 0.3188 | 0.5000 | 0.2268 | 0.6812 | 0.4052 | 0.6464 |
| brightness-only control | 0.5462 | 0.6003 | 0.7433 | 0.1813 | 0.7546 | 0.6795 | 0.5462 |
| ResNet-18 field+target (image probe) | 0.5423 | 0.5826 | 0.7450 | 0.1812 | 0.7156 | 0.6297 | 0.5423 |
| ConvNeXt-Tiny field+target (image probe) | 0.5378 | 0.6122 | 0.7487 | 0.1787 | 0.7294 | 0.6625 | 0.5378 |

Secondary (NOT the comparison): the image probe's saved predictions, fitted on the probe's own training clumps, restricted to the same 436 validation clumps, sample B, binary_class

| label | log_loss | average_precision | roc_auc | brier | accuracy | macro_f1 | log_loss_sklearn_eps |
|---|---|---|---|---|---|---|---|
| ResNet-18 field+target (image probe) | 0.5409 | 0.5953 | 0.7463 | 0.1804 | 0.7156 | 0.6318 | 0.5409 |
| ConvNeXt-Tiny field+target (image probe) | 0.5360 | 0.6167 | 0.7488 | 0.1781 | 0.7317 | 0.6628 | 0.5360 |
| brightness-only control | 0.5471 | 0.5955 | 0.7413 | 0.1818 | 0.7546 | 0.6814 | 0.5471 |
| constant (probe's own training rate) | 0.6474 | 0.3188 | 0.5000 | 0.2273 | 0.6812 | 0.4052 | 0.6474 |

## Sample A, presence, seed42 (full 14-feature set; 1790 validation clumps; round-2 image rows on 1787)

| model | log_loss | average_precision | roc_auc | brier | accuracy | macro_f1 | log_loss_sklearn_eps |
|---|---|---|---|---|---|---|---|
| LightGBM, frozen (macro_f1@0.5-selected) | 0.7583 | 0.4037 | 0.6682 | 0.2017 | 0.7441 | 0.5916 | 0.7583 |
| LightGBM, log_loss-optimal | 0.4865 | 0.4729 | 0.7402 | 0.1584 | 0.7732 | 0.5903 | 0.4865 |
| linear L2, with missingness indicators | 0.4888 | 0.4768 | 0.7291 | 0.1580 | 0.7788 | 0.6167 | 0.4888 |
| linear L2, no missingness indicators | 0.4912 | 0.4758 | 0.7260 | 0.1585 | 0.7866 | 0.6284 | 0.4912 |
| random forest, frozen (macro_f1@0.5-selected) | 0.5242 | 0.4315 | 0.7147 | 0.1656 | 0.7693 | 0.6076 | 0.5251 |
| random forest, log_loss-optimal | 0.4878 | 0.4723 | 0.7360 | 0.1588 | 0.7754 | 0.5997 | 0.4878 |
| constant (shared-train rate) | 0.5524 | 0.2395 | 0.5000 | 0.1828 | 0.7605 | 0.4320 | 0.5524 |
| brightness-only control | 0.4686 | 0.5317 | 0.7541 | 0.1509 | 0.7890 | 0.6104 | 0.4686 |
| ResNet-18 field+target (image probe) | 0.4822 | 0.4761 | 0.7447 | 0.1568 | 0.7756 | 0.5761 | 0.4822 |
| ConvNeXt-Tiny field+target (image probe) | 0.4755 | 0.4916 | 0.7504 | 0.1550 | 0.7806 | 0.5977 | 0.4755 |

## Sample A, presence, seed42: like for like on the 1787 clumps common to the v3.2 cohort and the round-2 image outputs (tabular models rescored on them)

| model | log_loss | average_precision | roc_auc | brier | accuracy | macro_f1 | log_loss_sklearn_eps |
|---|---|---|---|---|---|---|---|
| LightGBM, frozen (macro_f1@0.5-selected) | 0.7538 | 0.4008 | 0.6694 | 0.2009 | 0.7448 | 0.5914 | 0.7538 |
| LightGBM, log_loss-optimal | 0.4853 | 0.4710 | 0.7402 | 0.1579 | 0.7739 | 0.5899 | 0.4853 |
| linear L2, with missingness indicators | 0.4877 | 0.4752 | 0.7294 | 0.1576 | 0.7795 | 0.6165 | 0.4877 |
| linear L2, no missingness indicators | 0.4900 | 0.4743 | 0.7265 | 0.1580 | 0.7874 | 0.6283 | 0.4900 |
| random forest, frozen (macro_f1@0.5-selected) | 0.5236 | 0.4289 | 0.7141 | 0.1653 | 0.7700 | 0.6074 | 0.5245 |
| random forest, log_loss-optimal | 0.4868 | 0.4699 | 0.7361 | 0.1583 | 0.7762 | 0.5994 | 0.4868 |
| constant (shared-train rate) | 0.5524 | 0.2395 | 0.5000 | 0.1828 | 0.7605 | 0.4320 | 0.5524 |
| brightness-only control | 0.4686 | 0.5317 | 0.7541 | 0.1509 | 0.7890 | 0.6104 | 0.4686 |
| ResNet-18 field+target (image probe) | 0.4822 | 0.4761 | 0.7447 | 0.1568 | 0.7756 | 0.5761 | 0.4822 |
| ConvNeXt-Tiny field+target (image probe) | 0.4755 | 0.4916 | 0.7504 | 0.1550 | 0.7806 | 0.5977 | 0.4755 |

## Sample A, presence, mean3 (full 14-feature set; 1790 validation clumps; round-2 image rows on 1787)

| model | log_loss | average_precision | roc_auc | brier | accuracy | macro_f1 | log_loss_sklearn_eps |
|---|---|---|---|---|---|---|---|
| LightGBM, frozen (macro_f1@0.5-selected) | 0.7583 | 0.4037 | 0.6682 | 0.2017 | 0.7441 | 0.5916 | 0.7583 |
| LightGBM, log_loss-optimal | 0.4865 | 0.4729 | 0.7402 | 0.1584 | 0.7732 | 0.5903 | 0.4865 |
| linear L2, with missingness indicators | 0.4888 | 0.4768 | 0.7291 | 0.1580 | 0.7788 | 0.6167 | 0.4888 |
| linear L2, no missingness indicators | 0.4912 | 0.4758 | 0.7260 | 0.1585 | 0.7866 | 0.6284 | 0.4912 |
| random forest, frozen (macro_f1@0.5-selected) | 0.5232 | 0.4333 | 0.7165 | 0.1651 | 0.7663 | 0.5995 | 0.5240 |
| random forest, log_loss-optimal | 0.4881 | 0.4688 | 0.7360 | 0.1588 | 0.7715 | 0.5858 | 0.4881 |
| constant (shared-train rate) | 0.5524 | 0.2395 | 0.5000 | 0.1828 | 0.7605 | 0.4320 | 0.5524 |
| brightness-only control | 0.4686 | 0.5317 | 0.7541 | 0.1509 | 0.7890 | 0.6104 | 0.4686 |
| ResNet-18 field+target (image probe) | 0.4822 | 0.4761 | 0.7447 | 0.1568 | 0.7756 | 0.5761 | 0.4822 |
| ConvNeXt-Tiny field+target (image probe) | 0.4755 | 0.4916 | 0.7504 | 0.1550 | 0.7806 | 0.5977 | 0.4755 |

## Sample A, presence, mean3: like for like on the 1787 clumps common to the v3.2 cohort and the round-2 image outputs (tabular models rescored on them)

| model | log_loss | average_precision | roc_auc | brier | accuracy | macro_f1 | log_loss_sklearn_eps |
|---|---|---|---|---|---|---|---|
| LightGBM, frozen (macro_f1@0.5-selected) | 0.7538 | 0.4008 | 0.6694 | 0.2009 | 0.7448 | 0.5914 | 0.7538 |
| LightGBM, log_loss-optimal | 0.4853 | 0.4710 | 0.7402 | 0.1579 | 0.7739 | 0.5899 | 0.4853 |
| linear L2, with missingness indicators | 0.4877 | 0.4752 | 0.7294 | 0.1576 | 0.7795 | 0.6165 | 0.4877 |
| linear L2, no missingness indicators | 0.4900 | 0.4743 | 0.7265 | 0.1580 | 0.7874 | 0.6283 | 0.4900 |
| random forest, frozen (macro_f1@0.5-selected) | 0.5224 | 0.4311 | 0.7163 | 0.1648 | 0.7670 | 0.5993 | 0.5233 |
| random forest, log_loss-optimal | 0.4871 | 0.4660 | 0.7359 | 0.1584 | 0.7722 | 0.5854 | 0.4871 |
| constant (shared-train rate) | 0.5524 | 0.2395 | 0.5000 | 0.1828 | 0.7605 | 0.4320 | 0.5524 |
| brightness-only control | 0.4686 | 0.5317 | 0.7541 | 0.1509 | 0.7890 | 0.6104 | 0.4686 |
| ResNet-18 field+target (image probe) | 0.4822 | 0.4761 | 0.7447 | 0.1568 | 0.7756 | 0.5761 | 0.4822 |
| ConvNeXt-Tiny field+target (image probe) | 0.4755 | 0.4916 | 0.7504 | 0.1550 | 0.7806 | 0.5977 | 0.4755 |

Secondary (NOT the comparison): the image probe's saved predictions, fitted on the probe's own training clumps, restricted to the same 1790 validation clumps, sample A, presence

| label | log_loss | average_precision | roc_auc | brier | accuracy | macro_f1 | log_loss_sklearn_eps |
|---|---|---|---|---|---|---|---|
| ResNet-18 field+target (image probe) | 0.4818 | 0.4768 | 0.7457 | 0.1567 | 0.7745 | 0.5727 | 0.4818 |
| ConvNeXt-Tiny field+target (image probe) | 0.4755 | 0.4913 | 0.7504 | 0.1550 | 0.7806 | 0.5932 | 0.4755 |
| brightness-only control | 0.4689 | 0.5298 | 0.7539 | 0.1510 | 0.7868 | 0.6063 | 0.4689 |
| constant (probe's own training rate) | 0.5527 | 0.2395 | 0.5000 | 0.1829 | 0.7605 | 0.4320 | 0.5527 |

## Sample A, binary_class, seed42 (full 14-feature set; 428 validation clumps; round-2 image rows on 428)

| model | log_loss | average_precision | roc_auc | brier | accuracy | macro_f1 | log_loss_sklearn_eps |
|---|---|---|---|---|---|---|---|
| LightGBM, frozen (macro_f1@0.5-selected) | 0.5576 | 0.5978 | 0.7227 | 0.1864 | 0.7547 | 0.6887 | 0.5576 |
| linear L2, with missingness indicators | 0.5625 | 0.5901 | 0.7311 | 0.1876 | 0.7383 | 0.6774 | 0.5625 |
| linear L2, no missingness indicators | 0.5631 | 0.5977 | 0.7316 | 0.1872 | 0.7336 | 0.6716 | 0.5631 |
| random forest, frozen (macro_f1@0.5-selected) | 0.5646 | 0.6013 | 0.7104 | 0.1895 | 0.7407 | 0.6531 | 0.5646 |
| constant (shared-train rate) | 0.6480 | 0.3224 | 0.5000 | 0.2276 | 0.6776 | 0.4039 | 0.6480 |
| brightness-only control | 0.5482 | 0.6038 | 0.7442 | 0.1821 | 0.7523 | 0.6777 | 0.5482 |
| ResNet-18 field+target (image probe) | 0.5456 | 0.5941 | 0.7486 | 0.1810 | 0.7243 | 0.6412 | 0.5456 |
| ConvNeXt-Tiny field+target (image probe) | 0.5376 | 0.6168 | 0.7509 | 0.1782 | 0.7383 | 0.6758 | 0.5376 |

## Sample A, binary_class, mean3 (full 14-feature set; 428 validation clumps; round-2 image rows on 428)

| model | log_loss | average_precision | roc_auc | brier | accuracy | macro_f1 | log_loss_sklearn_eps |
|---|---|---|---|---|---|---|---|
| LightGBM, frozen (macro_f1@0.5-selected) | 0.5576 | 0.5978 | 0.7227 | 0.1864 | 0.7547 | 0.6887 | 0.5576 |
| linear L2, with missingness indicators | 0.5625 | 0.5901 | 0.7311 | 0.1876 | 0.7383 | 0.6774 | 0.5625 |
| linear L2, no missingness indicators | 0.5631 | 0.5977 | 0.7316 | 0.1872 | 0.7336 | 0.6716 | 0.5631 |
| random forest, frozen (macro_f1@0.5-selected) | 0.5623 | 0.6016 | 0.7148 | 0.1886 | 0.7407 | 0.6553 | 0.5623 |
| constant (shared-train rate) | 0.6480 | 0.3224 | 0.5000 | 0.2276 | 0.6776 | 0.4039 | 0.6480 |
| brightness-only control | 0.5482 | 0.6038 | 0.7442 | 0.1821 | 0.7523 | 0.6777 | 0.5482 |
| ResNet-18 field+target (image probe) | 0.5456 | 0.5941 | 0.7486 | 0.1810 | 0.7243 | 0.6412 | 0.5456 |
| ConvNeXt-Tiny field+target (image probe) | 0.5376 | 0.6168 | 0.7509 | 0.1782 | 0.7383 | 0.6758 | 0.5376 |

Secondary (NOT the comparison): the image probe's saved predictions, fitted on the probe's own training clumps, restricted to the same 428 validation clumps, sample A, binary_class

| label | log_loss | average_precision | roc_auc | brier | accuracy | macro_f1 | log_loss_sklearn_eps |
|---|---|---|---|---|---|---|---|
| ResNet-18 field+target (image probe) | 0.5434 | 0.6018 | 0.7490 | 0.1805 | 0.7220 | 0.6413 | 0.5434 |
| ConvNeXt-Tiny field+target (image probe) | 0.5355 | 0.6256 | 0.7518 | 0.1777 | 0.7313 | 0.6645 | 0.5355 |
| brightness-only control | 0.5485 | 0.6026 | 0.7437 | 0.1823 | 0.7570 | 0.6874 | 0.5485 |
| constant (probe's own training rate) | 0.6490 | 0.3224 | 0.5000 | 0.2281 | 0.6776 | 0.4039 | 0.6490 |

