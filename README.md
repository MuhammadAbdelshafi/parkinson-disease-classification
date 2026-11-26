# Parkinson's Disease Classification Using Voice Features

An educational machine learning project exploring binary classification of Parkinson's disease using acoustic features extracted from voice recordings. The focus is on a structured, subject-independent evaluation workflow, prevention of data leakage, and critical interpretation of model performance.

## Dataset

The project uses the Parkinson's voice dataset (`parkinsons.data`), available from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/174/parkinsons).

| Characteristic | Value |
| --- | ---: |
| Voice recordings | 195 |
| Subjects (as identified in the notebook) | 32 |
| Numerical features | 22 |
| Training recordings / subjects | 152 / 25 |
| Test recordings / subjects | 43 / 7 |

The features describe fundamental frequency, jitter, shimmer, noise-to-harmonics characteristics, and nonlinear voice dynamics. The binary target is `status` (0 = healthy control, 1 = Parkinson's disease). Recording identifiers and subject IDs are excluded from model inputs.

## Machine Learning Workflow

1. Inspect the dataset and identify subjects from recording identifiers.
2. Split the data by subject to prevent recordings from the same person appearing in both training and test sets.
3. Perform exploratory data analysis on training data only.
4. Standardize numerical features inside a scikit-learn pipeline.
5. Compare baseline classifiers: Dummy Classifier, Logistic Regression, Random Forest, and Support Vector Machine.
6. Assess baseline performance across 20 random seeds using stratified group cross-validation.
7. Perform three-fold nested group cross-validation for hyperparameter tuning and decision threshold selection.
8. Select Logistic Regression based on mean outer-fold performance and tune it on the full training set.
9. Select the final decision threshold using out-of-fold training predictions.
10. Evaluate the fixed model and threshold on the held-out test set, visualize results, and conduct a preliminary leakage audit.

Hyperparameters are selected using mean ROC-AUC. The decision threshold is selected to maximize sensitivity subject to specificity of at least 90% on the threshold-selection data. This is an experimental operating-point constraint, not a clinically validated requirement or a guarantee of test performance.

## Results

### Nested cross-validation

Mean performance across the three outer folds:

| Model | Sensitivity | Specificity |
| --- | ---: | ---: |
| Logistic Regression | 29.13% | 88.89% |
| Random Forest | 27.03% | 77.78% |
| Support Vector Machine | 14.09% | 88.89% |

Logistic Regression was selected because it achieved the highest mean sensitivity and tied for the highest mean specificity. No model achieved the specificity target on average.

### Final model configuration

| Setting | Value |
| --- | ---: |
| Classifier | Logistic Regression |
| Regularization parameter (`C`) | 0.01 |
| Mean tuning CV ROC-AUC | 0.7143 |
| Decision threshold | 0.8103574985 |

### Performance across evaluation stages

| Stage (Logistic Regression) | Sensitivity | Specificity |
| --- | ---: | ---: |
| Nested cross-validation (mean) | 29.13% | 88.89% |
| Final out-of-fold threshold selection | 39.66% | 91.67% |
| Held-out test | 96.77% | 91.67% |

The out-of-fold threshold-selection results are not an independent performance estimate.

### Held-out test metrics

| Metric | Value |
| --- | ---: |
| Accuracy | 95.35% |
| Sensitivity | 96.77% |
| Specificity | 91.67% |
| Precision | 96.77% |
| F1-score | 0.9677 |
| ROC-AUC | 0.9973 |

Confusion matrix (rows = actual class; columns = predicted class):

| | Healthy | Parkinson's |
| --- | ---: | ---: |
| Healthy | 11 | 1 |
| Parkinson's | 1 | 30 |

All reported classification metrics are recording-level metrics, not aggregated patient-level metrics.

## Data Leakage Prevention

- Subject-independent train/test splitting and stratified group cross-validation.
- Training-only exploratory data analysis.
- Feature scaling within the model pipeline.
- No observed overlap in subject identifiers or identical feature rows between training and test sets.
- No obvious target or identifier columns among the model features.
- Test data excluded from model selection, hyperparameter tuning, and threshold selection.

These preliminary checks reduce leakage risk but do not establish that every possible form of leakage has been excluded.

## Discussion and Limitations

The held-out test performance was substantially higher than the cross-validation estimates. The small number of independent subjects, sampling variability, differences in case difficulty, and the larger final training set are plausible explanations. The cause has not been established.

The test set contains only seven subjects, including two healthy controls. Multiple recordings from the same subject are correlated, so 43 test recordings do not represent 43 independent individuals. Hyperparameters and thresholds also varied across validation folds. No external validation or aggregated patient-level evaluation was performed.

The high test ROC-AUC and sensitivity should therefore not be interpreted as reliable estimates of clinical performance. The main contribution of this project is the learning workflow and its evaluation methodology, including recognition of uncertainty in small grouped datasets.

## Installation and Usage

Use Python with NumPy, pandas, scikit-learn, Matplotlib, and Jupyter. From the repository root, install the dependencies (once `requirements.txt` is available):

```bash
pip install -r requirements.txt
```

Download `parkinsons.data` from the linked UCI dataset page and place it in the directory expected by the current notebook:

```text
PD Classification V3/data/raw/parkinsons.data
```

Start Jupyter from the repository root:

```bash
jupyter notebook
```

Open `PD_Classification_Final.ipynb`, restart the kernel, and run all cells in order. The notebook includes the analysis, model comparisons, final evaluation, and plots.

## Disclaimer

This project is for educational and research-learning purposes only. It is not a clinically validated diagnostic system and must not be used for medical diagnosis, screening, or patient management.
