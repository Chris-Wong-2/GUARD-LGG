# GUARD-LGG

**MRI radiomics and machine-learning pipeline for predicting early radiographic response in patients with low-grade glioma.**

This project provides a research workflow for processing preoperative magnetic resonance imaging, extracting radiomic features, training an XGBoost-based classifier, generating predictions, visualizing model performance, and reporting overall and center-level evaluation metrics. The target outcome is binary early radiographic response classification: **responder** versus **non-responder**.

## Workflow

The repository is organized into five stages:

```text
GUARD-LGG/
├── 1-Image Preprocessing/
│   ├── 1-anonymize_dicom.py
│   ├── 2-dicom_to_nifti.py
│   ├── 3-co-registration.py
│   ├── 4-resample.py
│   └── 5-normalization.py
├── 2-Feature Extraction/
│   ├── extract_radiomics_features.py
│   └── parameters.yaml
├── 3-Model Development/
│   ├── train.py
│   └── predict.py
├── 4-Visualization/
│   ├── roc_curves.py
│   └── calibration_curves.py
└── 5-Statistical Analysis/
    ├── overall_performance.py
    └── center_level_performance.py
```

### 1. Image preprocessing

The preprocessing scripts support:

- DICOM de-identification
- DICOM-to-NIfTI conversion with `dcm2niix`
- Rigid co-registration of MRI sequences to T2-weighted imaging with ANTsPy
- Voxel-spacing resampling with SimpleITK
- Z-score intensity normalization of NIfTI images

### 2. Radiomics feature extraction

`extract_radiomics_features.py` uses PyRadiomics and the supplied `parameters.yaml` configuration to extract radiomic features from NIfTI images and corresponding segmentation masks.

The script checks whether each mask contains a valid region of interest, converts nonzero mask labels to a binary ROI when necessary, and exports the extracted features to an Excel file.

### 3. Model development

The model-development workflow uses a hybrid feature set containing clinical variables and radiomic features from preoperative MRI.

The classifier is based on XGBoost and includes:

- SMOTE applied inside the cross-validation pipeline
- Stratified cross-validation
- Randomized hyperparameter search
- ROC AUC as the model-selection metric
- Evaluation on test, external-validation, and prospective-validation datasets

### 4. Visualization

The visualization scripts generate:

- ROC curves with AUC and confidence intervals
- Calibration curves with bootstrap confidence intervals
- Brier scores
- CSV files containing plotted metrics and calibration points

### 5. Statistical analysis

The statistical-analysis scripts calculate:

- AUC
- Accuracy
- Sensitivity
- Specificity
- F1-score
- Positive predictive value
- Negative predictive value
- Confidence intervals
- Overall dataset-level performance
- Center-level performance for multicenter data
