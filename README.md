NeuroBED_ML

This repository accompanies the manuscript:

Multimodal Machine Learning Reveals Neurobiological Signatures of Binge-Type Eating Disorders.
Rommerskirchen, L., Skunde, M., Bendszus, M., Herzog, W., Friederich, H.-C., & Simon, J. J. (2025).


Overview

NeuroBED_ML provides the full machine learning framework, analysis outputs, and supplementary materials used in the above study.
The project applies a comprehensive multimodal predictive modeling approach to examine how brain, behavioral, and peripheral measures jointly characterize binge-type eating disorders, including bulimia nervosa (BN) and binge-eating disorder (BED).

A total of 1512 machine learning models were trained to predict diagnostic contrasts and dimensional symptom domains across multiple data modalities:

- Resting-state fMRI (rsfMRI) 
- Task-based fMRI (food and monetary reward paradigms)
- Behavioral & cognitive task performance
- Peripheral blood biomarkers
- Structural MRI (gray matter morphometry)

Each model was evaluated using a cross-validated SVM/SVR pipeline with fold-wise PCA and late fusion for multimodal setups.

Key Findings

- Resting-state connectivity was the most reliable predictor of patient–control status.
- Task-based fMRI (food stimuli) and blood markers best distinguished BN from BED.
- Multimodal fusion generally did not outperform the best unimodal models, except for weight fluctuation and monitoring behavior, where combining rsfMRI with blood markers improved prediction.
- Findings underscore the target-dependence of multimodal fusion — stable brain connectivity patterns capture transdiagnostic traits, while peripheral and task-based signals capture active, disorder-specific processes.

Repository Contents
....


Citation

If you use this repository or its results, please cite:

....


Notes

Raw data and trained models are available from the corresponding author upon reasonable request.

All code is provided under the MIT License unless otherwise specified.
