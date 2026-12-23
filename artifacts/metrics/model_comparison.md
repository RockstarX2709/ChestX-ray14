# Model Evaluation and Comparison Report

Evaluated on the untouched patient-disjoint test split (816 real NIH ChestX-ray14 images). Per-class thresholds were optimized strictly on the validation split (816 images) using `f1`.

## Macro Comparison Summary

| model       |   parameters_m |   best_epoch |   best_val_loss |   val_macro_roc_auc |   train_seconds |   macro_roc_auc |   macro_pr_auc |   macro_precision_tuned |   macro_recall_tuned |   macro_sensitivity_tuned |   macro_specificity_tuned |   macro_f1_tuned |   macro_f1_default_0.5 |   macro_sensitivity_default_0.5 |   macro_specificity_default_0.5 |
|:------------|---------------:|-------------:|----------------:|--------------------:|----------------:|----------------:|---------------:|------------------------:|---------------------:|--------------------------:|--------------------------:|-----------------:|-----------------------:|--------------------------------:|--------------------------------:|
| densenet121 |           6.97 |            6 |          0.9593 |              0.7338 |          1354.4 |          0.7552 |         0.164  |                  0.143  |               0.3054 |                    0.3054 |                    0.902  |           0.1748 |                 0.1966 |                          0.4279 |                          0.8517 |
| resnet50    |          23.54 |            6 |          1.0073 |              0.7164 |          1826.7 |          0.7153 |         0.1322 |                  0.1204 |               0.3014 |                    0.3014 |                    0.8638 |           0.1463 |                 0.145  |                          0.3036 |                          0.8621 |
| custom_cnn  |           2.35 |            6 |          0.9119 |              0.6862 |           480.5 |          0.6744 |         0.0909 |                  0.0979 |               0.2425 |                    0.2425 |                    0.8647 |           0.116  |                 0.1234 |                          0.2986 |                          0.8592 |

**Top-performing model by Test Macro ROC-AUC:** `densenet121`

## Per-Class ROC-AUC Across Models

| Disease            |   custom_cnn ROC-AUC |   custom_cnn F1 |   resnet50 ROC-AUC |   resnet50 F1 |   densenet121 ROC-AUC |   densenet121 F1 |
|:-------------------|---------------------:|----------------:|-------------------:|--------------:|----------------------:|-----------------:|
| Atelectasis        |               0.647  |          0.0909 |             0.7041 |        0.2093 |                0.711  |           0.2847 |
| Cardiomegaly       |               0.8347 |          0.1    |             0.8166 |        0.339  |                0.936  |           0.5    |
| Effusion           |               0.7426 |          0.3045 |             0.8109 |        0.3535 |                0.8417 |           0.3602 |
| Infiltration       |               0.5989 |          0.325  |             0.6374 |        0.3264 |                0.6347 |           0.3397 |
| Mass               |               0.5839 |          0.0769 |             0.5279 |        0.0235 |                0.5678 |           0.0476 |
| Nodule             |               0.5443 |          0.0914 |             0.5191 |        0.0263 |                0.5898 |           0.1324 |
| Pneumonia          |               0.6025 |          0.0412 |             0.726  |        0.0556 |                0.6798 |           0.0441 |
| Pneumothorax       |               0.7415 |          0.15   |             0.8404 |        0.2449 |                0.7673 |           0.1333 |
| Consolidation      |               0.7881 |          0.1963 |             0.8024 |        0.1661 |                0.8159 |           0.2065 |
| Edema              |               0.7936 |          0.0588 |             0.6999 |        0      |                0.8396 |           0.1299 |
| Emphysema          |               0.6858 |          0      |             0.7355 |        0.087  |                0.7885 |           0      |
| Fibrosis           |               0.6357 |          0.1311 |             0.7241 |        0.1304 |                0.7593 |           0.2182 |
| Pleural_Thickening |               0.5504 |          0.0576 |             0.7078 |        0.0859 |                0.7664 |           0.05   |
| Hernia             |               0.6921 |          0      |             0.7614 |        0      |                0.8744 |           0      |
