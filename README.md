# NeuroBED_ML

This repository accompanies the manuscript:

> **Multimodal Machine Learning Reveals Neurobiological Signatures of Binge-Type Eating Disorders**  
> *Rommerskirchen, L., Skunde, M., Bendszus, M., Herzog, W., Friederich, H.-C., & Simon, J. J. (2025)*  

---

## Overview

**NeuroBED_ML** provides the full machine-learning framework, analysis outputs, and supplementary materials used in the above study.  
The project applies a **comprehensive multimodal predictive modeling approach** to examine how brain, behavioral, and peripheral measures jointly characterize binge-type eating disorders — including **bulimia nervosa (BN)** and **binge-eating disorder (BED)**.

A total of **1,512 machine-learning models** were trained to predict diagnostic contrasts and dimensional symptom domains across multiple data modalities:

- **Resting-state fMRI (rsfMRI)**
- **Task-based fMRI** (food- and monetary-reward paradigms)
- **Behavioral task performance**
- **Peripheral blood biomarkers**
- **Structural MRI** (gray-matter morphometry)

Each model was evaluated using a **cross-validated SVM/SVR pipeline** with **fold-wise PCA** and **late fusion** for multimodal setups.

---

## Key Findings

- **Resting-state connectivity** was the most reliable predictor of patient–control status.  
- **Task-based fMRI (food stimuli)** and **blood markers** best distinguished BN from BED.  
- **Multimodal fusion** did not generally outperform the best unimodal models,  
  except for **weight fluctuation and monitoring behavior**, where combining rsfMRI with blood markers improved prediction.  
- Findings highlight that predictive information is **target-dependent** —  
  stable connectivity patterns capture *transdiagnostic traits*, whereas task-evoked and peripheral measures capture *active, disorder-specific processes*.

---

## Repository Contents
```text
📁 NeuroBED_ML/
├── analysis/               # Main analysis directory
│   ├── data/               # Preprocessed feature data
│   ├── data_exploration/   # Data exploration and visualization notebooks
│   ├── data4ML/            # Feature data prepared for machine learning
│   ├── models/             # Analysis code for all model types (classification, regression, multimodal)
│   ├── plotting/           # Plotting and figure generation scripts
│   └── utils/              # Helper functions and shared utilities
└── README.md               # You are here
```

---

## 📄 Citation

If you use this repository or its results, please cite:

> Rommerskirchen, L., Skunde, M., Bendszus, M., Herzog, W., Friederich, H.-C., & Simon, J. J. (2025).  
> *Multimodal Machine Learning Reveals Neurobiological Signatures of Binge-Type Eating Disorders.*  
> [Manuscript in preparation]

---

## Notes

- Raw imaging data and trained model weights are available from the corresponding author upon reasonable request.  
- All analysis code is released under the **MIT License**, unless otherwise specified.  
- Please see the accompanying **Supplementary Materials** for methodological details and extended results.

---

**© 2025 NeuroBED_ML Authors** – University Hospital Heidelberg  
