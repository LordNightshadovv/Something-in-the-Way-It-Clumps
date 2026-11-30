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
| image_probe_v2 shared-train allsub resnet18 field | 0.4917 | 0.4727 | 0.7296 | 0.1601 | 0.7689 | 0.5721 | 0.4917 |
| image_probe_v2 own-train allsub resnet18 field | 0.4909 | 0.4729 | 0.7314 | 0.1599 | 0.7695 | 0.5737 | 0.4909 |
| image_probe_v2 shared-train allsub resnet18 field_target | 0.4860 | 0.4846 | 0.7425 | 0.1582 | 0.7684 | 0.5786 | 0.4860 |
| image_probe_v2 own-train allsub resnet18 field_target | 0.4852 | 0.4871 | 0.7437 | 0.1579 | 0.7700 | 0.5788 | 0.4852 |
| image_probe_v2 shared-train allsub convnext_tiny field | 0.4884 | 0.4761 | 0.7370 | 0.1597 | 0.7700 | 0.5513 | 0.4884 |
| image_probe_v2 own-train allsub convnext_tiny field | 0.4881 | 0.4768 | 0.7373 | 0.1596 | 0.7689 | 0.5492 | 0.4881 |
| image_probe_v2 shared-train allsub convnext_tiny field_target | 0.4828 | 0.4826 | 0.7433 | 0.1578 | 0.7767 | 0.5953 | 0.4828 |
| image_probe_v2 own-train allsub convnext_tiny field_target | 0.4821 | 0.4847 | 0.7447 | 0.1576 | 0.7756 | 0.5922 | 0.4821 |
| image_probe_v2 shared-train allsub bright_ell | 0.5036 | 0.4396 | 0.7230 | 0.1641 | 0.7645 | 0.5138 | 0.5036 |
| image_probe_v2 own-train allsub bright_ell | 0.5041 | 0.4468 | 0.7240 | 0.1633 | 0.7678 | 0.5372 | 0.5041 |
| image_probe_v2 shared-train allsub bright_field | 0.5184 | 0.3782 | 0.6878 | 0.1709 | 0.7496 | 0.4569 | 0.5184 |
| image_probe_v2 own-train allsub bright_field | 0.5187 | 0.3798 | 0.6894 | 0.1710 | 0.7501 | 0.4609 | 0.5187 |
| image_probe_v2 shared-train v1 bright_ell | 0.4688 | 0.5392 | 0.7594 | 0.1512 | 0.7855 | 0.6155 | 0.4688 |
| image_probe_v2 own-train v1 bright_ell | 0.4692 | 0.5395 | 0.7585 | 0.1514 | 0.7833 | 0.6125 | 0.4692 |
| image_probe_v2 shared-train v1 bright_field | 0.4979 | 0.4577 | 0.7192 | 0.1627 | 0.7695 | 0.5482 | 0.4979 |
| image_probe_v2 own-train v1 bright_field | 0.4980 | 0.4552 | 0.7187 | 0.1628 | 0.7684 | 0.5474 | 0.4980 |
| image_probe_v2 shared-train nosub bright_ell | 0.4754 | 0.5223 | 0.7521 | 0.1536 | 0.7839 | 0.5980 | 0.4754 |
| image_probe_v2 own-train nosub bright_ell | 0.4753 | 0.5214 | 0.7522 | 0.1536 | 0.7828 | 0.5982 | 0.4753 |
| image_probe_v2 shared-train nosub bright_field | 0.4991 | 0.4563 | 0.7176 | 0.1632 | 0.7684 | 0.5376 | 0.4991 |
| image_probe_v2 own-train nosub bright_field | 0.4992 | 0.4542 | 0.7176 | 0.1633 | 0.7684 | 0.5376 | 0.4992 |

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
| image_probe_v2 shared-train allsub resnet18 field | 0.4903 | 0.4717 | 0.7301 | 0.1596 | 0.7697 | 0.5716 | 0.4903 |
| image_probe_v2 own-train allsub resnet18 field | 0.4895 | 0.4720 | 0.7320 | 0.1593 | 0.7702 | 0.5732 | 0.4895 |
| image_probe_v2 shared-train allsub resnet18 field_target | 0.4847 | 0.4836 | 0.7427 | 0.1577 | 0.7691 | 0.5782 | 0.4847 |
| image_probe_v2 own-train allsub resnet18 field_target | 0.4839 | 0.4861 | 0.7441 | 0.1573 | 0.7708 | 0.5784 | 0.4839 |
| image_probe_v2 shared-train allsub convnext_tiny field | 0.4868 | 0.4761 | 0.7376 | 0.1590 | 0.7713 | 0.5524 | 0.4868 |
| image_probe_v2 own-train allsub convnext_tiny field | 0.4865 | 0.4768 | 0.7380 | 0.1589 | 0.7702 | 0.5503 | 0.4865 |
| image_probe_v2 shared-train allsub convnext_tiny field_target | 0.4813 | 0.4825 | 0.7437 | 0.1571 | 0.7780 | 0.5966 | 0.4813 |
| image_probe_v2 own-train allsub convnext_tiny field_target | 0.4806 | 0.4846 | 0.7451 | 0.1569 | 0.7769 | 0.5935 | 0.4806 |
| image_probe_v2 shared-train allsub bright_ell | 0.5023 | 0.4387 | 0.7227 | 0.1635 | 0.7658 | 0.5147 | 0.5023 |
| image_probe_v2 own-train allsub bright_ell | 0.5029 | 0.4458 | 0.7237 | 0.1628 | 0.7691 | 0.5382 | 0.5029 |
| image_probe_v2 shared-train allsub bright_field | 0.5172 | 0.3770 | 0.6877 | 0.1704 | 0.7508 | 0.4575 | 0.5172 |
| image_probe_v2 own-train allsub bright_field | 0.5174 | 0.3787 | 0.6893 | 0.1705 | 0.7514 | 0.4616 | 0.5174 |
| image_probe_v2 shared-train v1 bright_ell | 0.4673 | 0.5389 | 0.7595 | 0.1505 | 0.7868 | 0.6168 | 0.4673 |
| image_probe_v2 own-train v1 bright_ell | 0.4677 | 0.5392 | 0.7585 | 0.1507 | 0.7846 | 0.6138 | 0.4677 |
| image_probe_v2 shared-train v1 bright_field | 0.4962 | 0.4570 | 0.7194 | 0.1620 | 0.7708 | 0.5493 | 0.4962 |
| image_probe_v2 own-train v1 bright_field | 0.4964 | 0.4546 | 0.7190 | 0.1621 | 0.7697 | 0.5485 | 0.4964 |
| image_probe_v2 shared-train nosub bright_ell | 0.4738 | 0.5221 | 0.7522 | 0.1529 | 0.7852 | 0.5993 | 0.4738 |
| image_probe_v2 own-train nosub bright_ell | 0.4737 | 0.5212 | 0.7523 | 0.1529 | 0.7841 | 0.5995 | 0.4737 |
| image_probe_v2 shared-train nosub bright_field | 0.4975 | 0.4558 | 0.7176 | 0.1625 | 0.7697 | 0.5386 | 0.4975 |
| image_probe_v2 own-train nosub bright_field | 0.4977 | 0.4537 | 0.7176 | 0.1626 | 0.7697 | 0.5386 | 0.4977 |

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
| image_probe_v2 shared-train allsub resnet18 field | 0.4917 | 0.4727 | 0.7296 | 0.1601 | 0.7689 | 0.5721 | 0.4917 |
| image_probe_v2 own-train allsub resnet18 field | 0.4909 | 0.4729 | 0.7314 | 0.1599 | 0.7695 | 0.5737 | 0.4909 |
| image_probe_v2 shared-train allsub resnet18 field_target | 0.4860 | 0.4846 | 0.7425 | 0.1582 | 0.7684 | 0.5786 | 0.4860 |
| image_probe_v2 own-train allsub resnet18 field_target | 0.4852 | 0.4871 | 0.7437 | 0.1579 | 0.7700 | 0.5788 | 0.4852 |
| image_probe_v2 shared-train allsub convnext_tiny field | 0.4884 | 0.4761 | 0.7370 | 0.1597 | 0.7700 | 0.5513 | 0.4884 |
| image_probe_v2 own-train allsub convnext_tiny field | 0.4881 | 0.4768 | 0.7373 | 0.1596 | 0.7689 | 0.5492 | 0.4881 |
| image_probe_v2 shared-train allsub convnext_tiny field_target | 0.4828 | 0.4826 | 0.7433 | 0.1578 | 0.7767 | 0.5953 | 0.4828 |
| image_probe_v2 own-train allsub convnext_tiny field_target | 0.4821 | 0.4847 | 0.7447 | 0.1576 | 0.7756 | 0.5922 | 0.4821 |
| image_probe_v2 shared-train allsub bright_ell | 0.5036 | 0.4396 | 0.7230 | 0.1641 | 0.7645 | 0.5138 | 0.5036 |
| image_probe_v2 own-train allsub bright_ell | 0.5041 | 0.4468 | 0.7240 | 0.1633 | 0.7678 | 0.5372 | 0.5041 |
| image_probe_v2 shared-train allsub bright_field | 0.5184 | 0.3782 | 0.6878 | 0.1709 | 0.7496 | 0.4569 | 0.5184 |
| image_probe_v2 own-train allsub bright_field | 0.5187 | 0.3798 | 0.6894 | 0.1710 | 0.7501 | 0.4609 | 0.5187 |
| image_probe_v2 shared-train v1 bright_ell | 0.4688 | 0.5392 | 0.7594 | 0.1512 | 0.7855 | 0.6155 | 0.4688 |
| image_probe_v2 own-train v1 bright_ell | 0.4692 | 0.5395 | 0.7585 | 0.1514 | 0.7833 | 0.6125 | 0.4692 |
| image_probe_v2 shared-train v1 bright_field | 0.4979 | 0.4577 | 0.7192 | 0.1627 | 0.7695 | 0.5482 | 0.4979 |
| image_probe_v2 own-train v1 bright_field | 0.4980 | 0.4552 | 0.7187 | 0.1628 | 0.7684 | 0.5474 | 0.4980 |
| image_probe_v2 shared-train nosub bright_ell | 0.4754 | 0.5223 | 0.7521 | 0.1536 | 0.7839 | 0.5980 | 0.4754 |
| image_probe_v2 own-train nosub bright_ell | 0.4753 | 0.5214 | 0.7522 | 0.1536 | 0.7828 | 0.5982 | 0.4753 |
| image_probe_v2 shared-train nosub bright_field | 0.4991 | 0.4563 | 0.7176 | 0.1632 | 0.7684 | 0.5376 | 0.4991 |
| image_probe_v2 own-train nosub bright_field | 0.4992 | 0.4542 | 0.7176 | 0.1633 | 0.7684 | 0.5376 | 0.4992 |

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
| image_probe_v2 shared-train allsub resnet18 field | 0.4903 | 0.4717 | 0.7301 | 0.1596 | 0.7697 | 0.5716 | 0.4903 |
| image_probe_v2 own-train allsub resnet18 field | 0.4895 | 0.4720 | 0.7320 | 0.1593 | 0.7702 | 0.5732 | 0.4895 |
| image_probe_v2 shared-train allsub resnet18 field_target | 0.4847 | 0.4836 | 0.7427 | 0.1577 | 0.7691 | 0.5782 | 0.4847 |
| image_probe_v2 own-train allsub resnet18 field_target | 0.4839 | 0.4861 | 0.7441 | 0.1573 | 0.7708 | 0.5784 | 0.4839 |
| image_probe_v2 shared-train allsub convnext_tiny field | 0.4868 | 0.4761 | 0.7376 | 0.1590 | 0.7713 | 0.5524 | 0.4868 |
| image_probe_v2 own-train allsub convnext_tiny field | 0.4865 | 0.4768 | 0.7380 | 0.1589 | 0.7702 | 0.5503 | 0.4865 |
| image_probe_v2 shared-train allsub convnext_tiny field_target | 0.4813 | 0.4825 | 0.7437 | 0.1571 | 0.7780 | 0.5966 | 0.4813 |
| image_probe_v2 own-train allsub convnext_tiny field_target | 0.4806 | 0.4846 | 0.7451 | 0.1569 | 0.7769 | 0.5935 | 0.4806 |
| image_probe_v2 shared-train allsub bright_ell | 0.5023 | 0.4387 | 0.7227 | 0.1635 | 0.7658 | 0.5147 | 0.5023 |
| image_probe_v2 own-train allsub bright_ell | 0.5029 | 0.4458 | 0.7237 | 0.1628 | 0.7691 | 0.5382 | 0.5029 |
| image_probe_v2 shared-train allsub bright_field | 0.5172 | 0.3770 | 0.6877 | 0.1704 | 0.7508 | 0.4575 | 0.5172 |
| image_probe_v2 own-train allsub bright_field | 0.5174 | 0.3787 | 0.6893 | 0.1705 | 0.7514 | 0.4616 | 0.5174 |
| image_probe_v2 shared-train v1 bright_ell | 0.4673 | 0.5389 | 0.7595 | 0.1505 | 0.7868 | 0.6168 | 0.4673 |
| image_probe_v2 own-train v1 bright_ell | 0.4677 | 0.5392 | 0.7585 | 0.1507 | 0.7846 | 0.6138 | 0.4677 |
| image_probe_v2 shared-train v1 bright_field | 0.4962 | 0.4570 | 0.7194 | 0.1620 | 0.7708 | 0.5493 | 0.4962 |
| image_probe_v2 own-train v1 bright_field | 0.4964 | 0.4546 | 0.7190 | 0.1621 | 0.7697 | 0.5485 | 0.4964 |
| image_probe_v2 shared-train nosub bright_ell | 0.4738 | 0.5221 | 0.7522 | 0.1529 | 0.7852 | 0.5993 | 0.4738 |
| image_probe_v2 own-train nosub bright_ell | 0.4737 | 0.5212 | 0.7523 | 0.1529 | 0.7841 | 0.5995 | 0.4737 |
| image_probe_v2 shared-train nosub bright_field | 0.4975 | 0.4558 | 0.7176 | 0.1625 | 0.7697 | 0.5386 | 0.4975 |
| image_probe_v2 own-train nosub bright_field | 0.4977 | 0.4537 | 0.7176 | 0.1626 | 0.7697 | 0.5386 | 0.4977 |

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
| image_probe_v2 shared-train allsub resnet18 field | 0.5523 | 0.5767 | 0.7343 | 0.1850 | 0.7156 | 0.5977 | 0.5523 |
| image_probe_v2 own-train allsub resnet18 field | 0.5535 | 0.5728 | 0.7329 | 0.1857 | 0.7087 | 0.5923 | 0.5535 |
| image_probe_v2 shared-train allsub resnet18 field_target | 0.5451 | 0.6091 | 0.7481 | 0.1816 | 0.7431 | 0.6441 | 0.5451 |
| image_probe_v2 own-train allsub resnet18 field_target | 0.5468 | 0.6047 | 0.7468 | 0.1823 | 0.7431 | 0.6417 | 0.5468 |
| image_probe_v2 shared-train allsub convnext_tiny field | 0.5489 | 0.5920 | 0.7374 | 0.1832 | 0.7271 | 0.6304 | 0.5489 |
| image_probe_v2 own-train allsub convnext_tiny field | 0.5496 | 0.5988 | 0.7372 | 0.1832 | 0.7317 | 0.6342 | 0.5496 |
| image_probe_v2 shared-train allsub convnext_tiny field_target | 0.5433 | 0.6186 | 0.7403 | 0.1799 | 0.7477 | 0.6734 | 0.5433 |
| image_probe_v2 own-train allsub convnext_tiny field_target | 0.5440 | 0.6225 | 0.7402 | 0.1800 | 0.7477 | 0.6734 | 0.5440 |
| image_probe_v2 shared-train allsub bright_ell | 0.5542 | 0.5839 | 0.7315 | 0.1852 | 0.7454 | 0.6749 | 0.5542 |
| image_probe_v2 own-train allsub bright_ell | 0.5534 | 0.5906 | 0.7318 | 0.1849 | 0.7385 | 0.6671 | 0.5534 |
| image_probe_v2 shared-train allsub bright_field | 0.5881 | 0.5434 | 0.6680 | 0.1999 | 0.7087 | 0.5923 | 0.5881 |
| image_probe_v2 own-train allsub bright_field | 0.5883 | 0.5389 | 0.6680 | 0.2001 | 0.7133 | 0.5987 | 0.5883 |
| image_probe_v2 shared-train v1 bright_ell | 0.5462 | 0.6003 | 0.7433 | 0.1813 | 0.7546 | 0.6795 | 0.5462 |
| image_probe_v2 own-train v1 bright_ell | 0.5471 | 0.5955 | 0.7413 | 0.1818 | 0.7546 | 0.6814 | 0.5471 |
| image_probe_v2 shared-train v1 bright_field | 0.5721 | 0.5530 | 0.7031 | 0.1929 | 0.7156 | 0.6111 | 0.5721 |
| image_probe_v2 own-train v1 bright_field | 0.5731 | 0.5542 | 0.7019 | 0.1934 | 0.7202 | 0.6222 | 0.5731 |
| image_probe_v2 shared-train nosub bright_ell | 0.5538 | 0.5720 | 0.7330 | 0.1851 | 0.7339 | 0.6575 | 0.5538 |
| image_probe_v2 own-train nosub bright_ell | 0.5543 | 0.5715 | 0.7332 | 0.1854 | 0.7317 | 0.6555 | 0.5543 |
| image_probe_v2 shared-train nosub bright_field | 0.5754 | 0.5464 | 0.7080 | 0.1945 | 0.7156 | 0.5977 | 0.5754 |
| image_probe_v2 own-train nosub bright_field | 0.5763 | 0.5453 | 0.7075 | 0.1949 | 0.7133 | 0.5959 | 0.5763 |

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
| image_probe_v2 shared-train allsub resnet18 field | 0.5523 | 0.5767 | 0.7343 | 0.1850 | 0.7156 | 0.5977 | 0.5523 |
| image_probe_v2 own-train allsub resnet18 field | 0.5535 | 0.5728 | 0.7329 | 0.1857 | 0.7087 | 0.5923 | 0.5535 |
| image_probe_v2 shared-train allsub resnet18 field_target | 0.5451 | 0.6091 | 0.7481 | 0.1816 | 0.7431 | 0.6441 | 0.5451 |
| image_probe_v2 own-train allsub resnet18 field_target | 0.5468 | 0.6047 | 0.7468 | 0.1823 | 0.7431 | 0.6417 | 0.5468 |
| image_probe_v2 shared-train allsub convnext_tiny field | 0.5489 | 0.5920 | 0.7374 | 0.1832 | 0.7271 | 0.6304 | 0.5489 |
| image_probe_v2 own-train allsub convnext_tiny field | 0.5496 | 0.5988 | 0.7372 | 0.1832 | 0.7317 | 0.6342 | 0.5496 |
| image_probe_v2 shared-train allsub convnext_tiny field_target | 0.5433 | 0.6186 | 0.7403 | 0.1799 | 0.7477 | 0.6734 | 0.5433 |
| image_probe_v2 own-train allsub convnext_tiny field_target | 0.5440 | 0.6225 | 0.7402 | 0.1800 | 0.7477 | 0.6734 | 0.5440 |
| image_probe_v2 shared-train allsub bright_ell | 0.5542 | 0.5839 | 0.7315 | 0.1852 | 0.7454 | 0.6749 | 0.5542 |
| image_probe_v2 own-train allsub bright_ell | 0.5534 | 0.5906 | 0.7318 | 0.1849 | 0.7385 | 0.6671 | 0.5534 |
| image_probe_v2 shared-train allsub bright_field | 0.5881 | 0.5434 | 0.6680 | 0.1999 | 0.7087 | 0.5923 | 0.5881 |
| image_probe_v2 own-train allsub bright_field | 0.5883 | 0.5389 | 0.6680 | 0.2001 | 0.7133 | 0.5987 | 0.5883 |
| image_probe_v2 shared-train v1 bright_ell | 0.5462 | 0.6003 | 0.7433 | 0.1813 | 0.7546 | 0.6795 | 0.5462 |
| image_probe_v2 own-train v1 bright_ell | 0.5471 | 0.5955 | 0.7413 | 0.1818 | 0.7546 | 0.6814 | 0.5471 |
| image_probe_v2 shared-train v1 bright_field | 0.5721 | 0.5530 | 0.7031 | 0.1929 | 0.7156 | 0.6111 | 0.5721 |
| image_probe_v2 own-train v1 bright_field | 0.5731 | 0.5542 | 0.7019 | 0.1934 | 0.7202 | 0.6222 | 0.5731 |
| image_probe_v2 shared-train nosub bright_ell | 0.5538 | 0.5720 | 0.7330 | 0.1851 | 0.7339 | 0.6575 | 0.5538 |
| image_probe_v2 own-train nosub bright_ell | 0.5543 | 0.5715 | 0.7332 | 0.1854 | 0.7317 | 0.6555 | 0.5543 |
| image_probe_v2 shared-train nosub bright_field | 0.5754 | 0.5464 | 0.7080 | 0.1945 | 0.7156 | 0.5977 | 0.5754 |
| image_probe_v2 own-train nosub bright_field | 0.5763 | 0.5453 | 0.7075 | 0.1949 | 0.7133 | 0.5959 | 0.5763 |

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
| image_probe_v2 shared-train allsub resnet18 field | 0.4918 | 0.4658 | 0.7329 | 0.1602 | 0.7637 | 0.5279 | 0.4918 |
| image_probe_v2 own-train allsub resnet18 field | 0.4918 | 0.4650 | 0.7335 | 0.1602 | 0.7648 | 0.5256 | 0.4918 |
| image_probe_v2 shared-train allsub resnet18 field_target | 0.4857 | 0.4812 | 0.7388 | 0.1580 | 0.7698 | 0.5785 | 0.4857 |
| image_probe_v2 own-train allsub resnet18 field_target | 0.4856 | 0.4817 | 0.7390 | 0.1579 | 0.7732 | 0.5812 | 0.4856 |
| image_probe_v2 shared-train allsub convnext_tiny field | 0.4862 | 0.4747 | 0.7376 | 0.1588 | 0.7715 | 0.5520 | 0.4862 |
| image_probe_v2 own-train allsub convnext_tiny field | 0.4863 | 0.4744 | 0.7373 | 0.1588 | 0.7698 | 0.5494 | 0.4863 |
| image_probe_v2 shared-train allsub convnext_tiny field_target | 0.4806 | 0.4810 | 0.7443 | 0.1569 | 0.7749 | 0.5905 | 0.4806 |
| image_probe_v2 own-train allsub convnext_tiny field_target | 0.4802 | 0.4818 | 0.7451 | 0.1568 | 0.7771 | 0.5924 | 0.4802 |
| image_probe_v2 shared-train allsub bright_ell | 0.5011 | 0.4462 | 0.7233 | 0.1630 | 0.7698 | 0.5179 | 0.5011 |
| image_probe_v2 own-train allsub bright_ell | 0.5016 | 0.4532 | 0.7241 | 0.1622 | 0.7737 | 0.5437 | 0.5016 |
| image_probe_v2 shared-train allsub bright_field | 0.5158 | 0.3771 | 0.6866 | 0.1698 | 0.7542 | 0.4688 | 0.5158 |
| image_probe_v2 own-train allsub bright_field | 0.5160 | 0.3767 | 0.6855 | 0.1698 | 0.7553 | 0.4712 | 0.5160 |
| image_probe_v2 shared-train v1 bright_ell | 0.4672 | 0.5387 | 0.7588 | 0.1505 | 0.7877 | 0.6155 | 0.4672 |
| image_probe_v2 own-train v1 bright_ell | 0.4673 | 0.5386 | 0.7589 | 0.1506 | 0.7872 | 0.6150 | 0.4673 |
| image_probe_v2 shared-train v1 bright_field | 0.4937 | 0.4691 | 0.7206 | 0.1610 | 0.7709 | 0.5529 | 0.4937 |
| image_probe_v2 own-train v1 bright_field | 0.4938 | 0.4682 | 0.7203 | 0.1611 | 0.7709 | 0.5543 | 0.4938 |
| image_probe_v2 shared-train nosub bright_ell | 0.4746 | 0.5174 | 0.7510 | 0.1534 | 0.7827 | 0.5936 | 0.4746 |
| image_probe_v2 own-train nosub bright_ell | 0.4746 | 0.5178 | 0.7512 | 0.1533 | 0.7827 | 0.5912 | 0.4746 |
| image_probe_v2 shared-train nosub bright_field | 0.4958 | 0.4600 | 0.7186 | 0.1618 | 0.7704 | 0.5399 | 0.4958 |
| image_probe_v2 own-train nosub bright_field | 0.4959 | 0.4591 | 0.7186 | 0.1619 | 0.7704 | 0.5399 | 0.4959 |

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
| image_probe_v2 shared-train allsub resnet18 field | 0.4905 | 0.4649 | 0.7333 | 0.1596 | 0.7650 | 0.5289 | 0.4905 |
| image_probe_v2 own-train allsub resnet18 field | 0.4904 | 0.4641 | 0.7340 | 0.1596 | 0.7661 | 0.5266 | 0.4904 |
| image_probe_v2 shared-train allsub resnet18 field_target | 0.4844 | 0.4802 | 0.7391 | 0.1574 | 0.7706 | 0.5781 | 0.4844 |
| image_probe_v2 own-train allsub resnet18 field_target | 0.4843 | 0.4806 | 0.7393 | 0.1573 | 0.7739 | 0.5808 | 0.4843 |
| image_probe_v2 shared-train allsub convnext_tiny field | 0.4846 | 0.4746 | 0.7382 | 0.1581 | 0.7728 | 0.5531 | 0.4846 |
| image_probe_v2 own-train allsub convnext_tiny field | 0.4847 | 0.4744 | 0.7379 | 0.1581 | 0.7711 | 0.5505 | 0.4847 |
| image_probe_v2 shared-train allsub convnext_tiny field_target | 0.4791 | 0.4808 | 0.7446 | 0.1562 | 0.7762 | 0.5918 | 0.4791 |
| image_probe_v2 own-train allsub convnext_tiny field_target | 0.4787 | 0.4816 | 0.7454 | 0.1561 | 0.7784 | 0.5936 | 0.4787 |
| image_probe_v2 shared-train allsub bright_ell | 0.4998 | 0.4453 | 0.7230 | 0.1624 | 0.7711 | 0.5188 | 0.4998 |
| image_probe_v2 own-train allsub bright_ell | 0.5004 | 0.4522 | 0.7238 | 0.1616 | 0.7750 | 0.5447 | 0.5004 |
| image_probe_v2 shared-train allsub bright_field | 0.5146 | 0.3759 | 0.6864 | 0.1692 | 0.7555 | 0.4695 | 0.5146 |
| image_probe_v2 own-train allsub bright_field | 0.5148 | 0.3755 | 0.6852 | 0.1693 | 0.7566 | 0.4719 | 0.5148 |
| image_probe_v2 shared-train v1 bright_ell | 0.4657 | 0.5383 | 0.7587 | 0.1499 | 0.7890 | 0.6168 | 0.4657 |
| image_probe_v2 own-train v1 bright_ell | 0.4658 | 0.5381 | 0.7589 | 0.1500 | 0.7885 | 0.6163 | 0.4658 |
| image_probe_v2 shared-train v1 bright_field | 0.4920 | 0.4686 | 0.7209 | 0.1603 | 0.7722 | 0.5540 | 0.4920 |
| image_probe_v2 own-train v1 bright_field | 0.4922 | 0.4677 | 0.7206 | 0.1604 | 0.7722 | 0.5554 | 0.4922 |
| image_probe_v2 shared-train nosub bright_ell | 0.4730 | 0.5172 | 0.7511 | 0.1527 | 0.7840 | 0.5948 | 0.4730 |
| image_probe_v2 own-train nosub bright_ell | 0.4730 | 0.5176 | 0.7512 | 0.1526 | 0.7840 | 0.5925 | 0.4730 |
| image_probe_v2 shared-train nosub bright_field | 0.4942 | 0.4595 | 0.7186 | 0.1611 | 0.7717 | 0.5409 | 0.4942 |
| image_probe_v2 own-train nosub bright_field | 0.4943 | 0.4586 | 0.7186 | 0.1612 | 0.7717 | 0.5409 | 0.4943 |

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
| image_probe_v2 shared-train allsub resnet18 field | 0.4918 | 0.4658 | 0.7329 | 0.1602 | 0.7637 | 0.5279 | 0.4918 |
| image_probe_v2 own-train allsub resnet18 field | 0.4918 | 0.4650 | 0.7335 | 0.1602 | 0.7648 | 0.5256 | 0.4918 |
| image_probe_v2 shared-train allsub resnet18 field_target | 0.4857 | 0.4812 | 0.7388 | 0.1580 | 0.7698 | 0.5785 | 0.4857 |
| image_probe_v2 own-train allsub resnet18 field_target | 0.4856 | 0.4817 | 0.7390 | 0.1579 | 0.7732 | 0.5812 | 0.4856 |
| image_probe_v2 shared-train allsub convnext_tiny field | 0.4862 | 0.4747 | 0.7376 | 0.1588 | 0.7715 | 0.5520 | 0.4862 |
| image_probe_v2 own-train allsub convnext_tiny field | 0.4863 | 0.4744 | 0.7373 | 0.1588 | 0.7698 | 0.5494 | 0.4863 |
| image_probe_v2 shared-train allsub convnext_tiny field_target | 0.4806 | 0.4810 | 0.7443 | 0.1569 | 0.7749 | 0.5905 | 0.4806 |
| image_probe_v2 own-train allsub convnext_tiny field_target | 0.4802 | 0.4818 | 0.7451 | 0.1568 | 0.7771 | 0.5924 | 0.4802 |
| image_probe_v2 shared-train allsub bright_ell | 0.5011 | 0.4462 | 0.7233 | 0.1630 | 0.7698 | 0.5179 | 0.5011 |
| image_probe_v2 own-train allsub bright_ell | 0.5016 | 0.4532 | 0.7241 | 0.1622 | 0.7737 | 0.5437 | 0.5016 |
| image_probe_v2 shared-train allsub bright_field | 0.5158 | 0.3771 | 0.6866 | 0.1698 | 0.7542 | 0.4688 | 0.5158 |
| image_probe_v2 own-train allsub bright_field | 0.5160 | 0.3767 | 0.6855 | 0.1698 | 0.7553 | 0.4712 | 0.5160 |
| image_probe_v2 shared-train v1 bright_ell | 0.4672 | 0.5387 | 0.7588 | 0.1505 | 0.7877 | 0.6155 | 0.4672 |
| image_probe_v2 own-train v1 bright_ell | 0.4673 | 0.5386 | 0.7589 | 0.1506 | 0.7872 | 0.6150 | 0.4673 |
| image_probe_v2 shared-train v1 bright_field | 0.4937 | 0.4691 | 0.7206 | 0.1610 | 0.7709 | 0.5529 | 0.4937 |
| image_probe_v2 own-train v1 bright_field | 0.4938 | 0.4682 | 0.7203 | 0.1611 | 0.7709 | 0.5543 | 0.4938 |
| image_probe_v2 shared-train nosub bright_ell | 0.4746 | 0.5174 | 0.7510 | 0.1534 | 0.7827 | 0.5936 | 0.4746 |
| image_probe_v2 own-train nosub bright_ell | 0.4746 | 0.5178 | 0.7512 | 0.1533 | 0.7827 | 0.5912 | 0.4746 |
| image_probe_v2 shared-train nosub bright_field | 0.4958 | 0.4600 | 0.7186 | 0.1618 | 0.7704 | 0.5399 | 0.4958 |
| image_probe_v2 own-train nosub bright_field | 0.4959 | 0.4591 | 0.7186 | 0.1619 | 0.7704 | 0.5399 | 0.4959 |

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
| image_probe_v2 shared-train allsub resnet18 field | 0.4905 | 0.4649 | 0.7333 | 0.1596 | 0.7650 | 0.5289 | 0.4905 |
| image_probe_v2 own-train allsub resnet18 field | 0.4904 | 0.4641 | 0.7340 | 0.1596 | 0.7661 | 0.5266 | 0.4904 |
| image_probe_v2 shared-train allsub resnet18 field_target | 0.4844 | 0.4802 | 0.7391 | 0.1574 | 0.7706 | 0.5781 | 0.4844 |
| image_probe_v2 own-train allsub resnet18 field_target | 0.4843 | 0.4806 | 0.7393 | 0.1573 | 0.7739 | 0.5808 | 0.4843 |
| image_probe_v2 shared-train allsub convnext_tiny field | 0.4846 | 0.4746 | 0.7382 | 0.1581 | 0.7728 | 0.5531 | 0.4846 |
| image_probe_v2 own-train allsub convnext_tiny field | 0.4847 | 0.4744 | 0.7379 | 0.1581 | 0.7711 | 0.5505 | 0.4847 |
| image_probe_v2 shared-train allsub convnext_tiny field_target | 0.4791 | 0.4808 | 0.7446 | 0.1562 | 0.7762 | 0.5918 | 0.4791 |
| image_probe_v2 own-train allsub convnext_tiny field_target | 0.4787 | 0.4816 | 0.7454 | 0.1561 | 0.7784 | 0.5936 | 0.4787 |
| image_probe_v2 shared-train allsub bright_ell | 0.4998 | 0.4453 | 0.7230 | 0.1624 | 0.7711 | 0.5188 | 0.4998 |
| image_probe_v2 own-train allsub bright_ell | 0.5004 | 0.4522 | 0.7238 | 0.1616 | 0.7750 | 0.5447 | 0.5004 |
| image_probe_v2 shared-train allsub bright_field | 0.5146 | 0.3759 | 0.6864 | 0.1692 | 0.7555 | 0.4695 | 0.5146 |
| image_probe_v2 own-train allsub bright_field | 0.5148 | 0.3755 | 0.6852 | 0.1693 | 0.7566 | 0.4719 | 0.5148 |
| image_probe_v2 shared-train v1 bright_ell | 0.4657 | 0.5383 | 0.7587 | 0.1499 | 0.7890 | 0.6168 | 0.4657 |
| image_probe_v2 own-train v1 bright_ell | 0.4658 | 0.5381 | 0.7589 | 0.1500 | 0.7885 | 0.6163 | 0.4658 |
| image_probe_v2 shared-train v1 bright_field | 0.4920 | 0.4686 | 0.7209 | 0.1603 | 0.7722 | 0.5540 | 0.4920 |
| image_probe_v2 own-train v1 bright_field | 0.4922 | 0.4677 | 0.7206 | 0.1604 | 0.7722 | 0.5554 | 0.4922 |
| image_probe_v2 shared-train nosub bright_ell | 0.4730 | 0.5172 | 0.7511 | 0.1527 | 0.7840 | 0.5948 | 0.4730 |
| image_probe_v2 own-train nosub bright_ell | 0.4730 | 0.5176 | 0.7512 | 0.1526 | 0.7840 | 0.5925 | 0.4730 |
| image_probe_v2 shared-train nosub bright_field | 0.4942 | 0.4595 | 0.7186 | 0.1611 | 0.7717 | 0.5409 | 0.4942 |
| image_probe_v2 own-train nosub bright_field | 0.4943 | 0.4586 | 0.7186 | 0.1612 | 0.7717 | 0.5409 | 0.4943 |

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
| image_probe_v2 shared-train allsub resnet18 field | 0.5548 | 0.5783 | 0.7363 | 0.1859 | 0.7103 | 0.5897 | 0.5548 |
| image_probe_v2 own-train allsub resnet18 field | 0.5570 | 0.5954 | 0.7413 | 0.1870 | 0.7243 | 0.5947 | 0.5570 |
| image_probe_v2 shared-train allsub resnet18 field_target | 0.5472 | 0.6122 | 0.7490 | 0.1824 | 0.7430 | 0.6460 | 0.5472 |
| image_probe_v2 own-train allsub resnet18 field_target | 0.5487 | 0.6096 | 0.7466 | 0.1830 | 0.7407 | 0.6416 | 0.5487 |
| image_probe_v2 shared-train allsub convnext_tiny field | 0.5509 | 0.5909 | 0.7369 | 0.1839 | 0.7243 | 0.6277 | 0.5509 |
| image_probe_v2 own-train allsub convnext_tiny field | 0.5513 | 0.6003 | 0.7365 | 0.1839 | 0.7290 | 0.6340 | 0.5513 |
| image_probe_v2 shared-train allsub convnext_tiny field_target | 0.5453 | 0.6222 | 0.7398 | 0.1806 | 0.7570 | 0.6891 | 0.5453 |
| image_probe_v2 own-train allsub convnext_tiny field_target | 0.5454 | 0.6269 | 0.7398 | 0.1804 | 0.7547 | 0.6835 | 0.5454 |
| image_probe_v2 shared-train allsub bright_ell | 0.5564 | 0.5880 | 0.7322 | 0.1863 | 0.7407 | 0.6727 | 0.5564 |
| image_probe_v2 own-train allsub bright_ell | 0.5552 | 0.5929 | 0.7324 | 0.1858 | 0.7360 | 0.6686 | 0.5552 |
| image_probe_v2 shared-train allsub bright_field | 0.5895 | 0.5424 | 0.6706 | 0.2006 | 0.7056 | 0.5946 | 0.5895 |
| image_probe_v2 own-train allsub bright_field | 0.5894 | 0.5410 | 0.6713 | 0.2006 | 0.7056 | 0.5918 | 0.5894 |
| image_probe_v2 shared-train v1 bright_ell | 0.5481 | 0.6046 | 0.7423 | 0.1818 | 0.7617 | 0.6934 | 0.5481 |
| image_probe_v2 own-train v1 bright_ell | 0.5485 | 0.6026 | 0.7437 | 0.1823 | 0.7570 | 0.6874 | 0.5485 |
| image_probe_v2 shared-train v1 bright_field | 0.5749 | 0.5551 | 0.7025 | 0.1938 | 0.7126 | 0.6156 | 0.5749 |
| image_probe_v2 own-train v1 bright_field | 0.5755 | 0.5572 | 0.7018 | 0.1942 | 0.7103 | 0.6137 | 0.5755 |
| image_probe_v2 shared-train nosub bright_ell | 0.5566 | 0.5741 | 0.7326 | 0.1863 | 0.7313 | 0.6553 | 0.5566 |
| image_probe_v2 own-train nosub bright_ell | 0.5568 | 0.5736 | 0.7322 | 0.1865 | 0.7290 | 0.6552 | 0.5568 |
| image_probe_v2 shared-train nosub bright_field | 0.5788 | 0.5439 | 0.7042 | 0.1958 | 0.7103 | 0.5955 | 0.5788 |
| image_probe_v2 own-train nosub bright_field | 0.5794 | 0.5450 | 0.7039 | 0.1960 | 0.7103 | 0.5955 | 0.5794 |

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
| image_probe_v2 shared-train allsub resnet18 field | 0.5548 | 0.5783 | 0.7363 | 0.1859 | 0.7103 | 0.5897 | 0.5548 |
| image_probe_v2 own-train allsub resnet18 field | 0.5570 | 0.5954 | 0.7413 | 0.1870 | 0.7243 | 0.5947 | 0.5570 |
| image_probe_v2 shared-train allsub resnet18 field_target | 0.5472 | 0.6122 | 0.7490 | 0.1824 | 0.7430 | 0.6460 | 0.5472 |
| image_probe_v2 own-train allsub resnet18 field_target | 0.5487 | 0.6096 | 0.7466 | 0.1830 | 0.7407 | 0.6416 | 0.5487 |
| image_probe_v2 shared-train allsub convnext_tiny field | 0.5509 | 0.5909 | 0.7369 | 0.1839 | 0.7243 | 0.6277 | 0.5509 |
| image_probe_v2 own-train allsub convnext_tiny field | 0.5513 | 0.6003 | 0.7365 | 0.1839 | 0.7290 | 0.6340 | 0.5513 |
| image_probe_v2 shared-train allsub convnext_tiny field_target | 0.5453 | 0.6222 | 0.7398 | 0.1806 | 0.7570 | 0.6891 | 0.5453 |
| image_probe_v2 own-train allsub convnext_tiny field_target | 0.5454 | 0.6269 | 0.7398 | 0.1804 | 0.7547 | 0.6835 | 0.5454 |
| image_probe_v2 shared-train allsub bright_ell | 0.5564 | 0.5880 | 0.7322 | 0.1863 | 0.7407 | 0.6727 | 0.5564 |
| image_probe_v2 own-train allsub bright_ell | 0.5552 | 0.5929 | 0.7324 | 0.1858 | 0.7360 | 0.6686 | 0.5552 |
| image_probe_v2 shared-train allsub bright_field | 0.5895 | 0.5424 | 0.6706 | 0.2006 | 0.7056 | 0.5946 | 0.5895 |
| image_probe_v2 own-train allsub bright_field | 0.5894 | 0.5410 | 0.6713 | 0.2006 | 0.7056 | 0.5918 | 0.5894 |
| image_probe_v2 shared-train v1 bright_ell | 0.5481 | 0.6046 | 0.7423 | 0.1818 | 0.7617 | 0.6934 | 0.5481 |
| image_probe_v2 own-train v1 bright_ell | 0.5485 | 0.6026 | 0.7437 | 0.1823 | 0.7570 | 0.6874 | 0.5485 |
| image_probe_v2 shared-train v1 bright_field | 0.5749 | 0.5551 | 0.7025 | 0.1938 | 0.7126 | 0.6156 | 0.5749 |
| image_probe_v2 own-train v1 bright_field | 0.5755 | 0.5572 | 0.7018 | 0.1942 | 0.7103 | 0.6137 | 0.5755 |
| image_probe_v2 shared-train nosub bright_ell | 0.5566 | 0.5741 | 0.7326 | 0.1863 | 0.7313 | 0.6553 | 0.5566 |
| image_probe_v2 own-train nosub bright_ell | 0.5568 | 0.5736 | 0.7322 | 0.1865 | 0.7290 | 0.6552 | 0.5568 |
| image_probe_v2 shared-train nosub bright_field | 0.5788 | 0.5439 | 0.7042 | 0.1958 | 0.7103 | 0.5955 | 0.5788 |
| image_probe_v2 own-train nosub bright_field | 0.5794 | 0.5450 | 0.7039 | 0.1960 | 0.7103 | 0.5955 | 0.5794 |

Secondary (NOT the comparison): the image probe's saved predictions, fitted on the probe's own training clumps, restricted to the same 428 validation clumps, sample A, binary_class

| label | log_loss | average_precision | roc_auc | brier | accuracy | macro_f1 | log_loss_sklearn_eps |
|---|---|---|---|---|---|---|---|
| ResNet-18 field+target (image probe) | 0.5434 | 0.6018 | 0.7490 | 0.1805 | 0.7220 | 0.6413 | 0.5434 |
| ConvNeXt-Tiny field+target (image probe) | 0.5355 | 0.6256 | 0.7518 | 0.1777 | 0.7313 | 0.6645 | 0.5355 |
| brightness-only control | 0.5485 | 0.6026 | 0.7437 | 0.1823 | 0.7570 | 0.6874 | 0.5485 |
| constant (probe's own training rate) | 0.6490 | 0.3224 | 0.5000 | 0.2281 | 0.6776 | 0.4039 | 0.6490 |

