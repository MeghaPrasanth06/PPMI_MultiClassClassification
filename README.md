
# Multimodal Parkinson's Disease Severity Staging

A deep learning framework for four-class Parkinson's disease (PD) severity classification using longitudinal clinical assessments and DaTSCAN SPECT images from the [PPMI database](https://www.ppmi-info.org/).

### Severity classes

| Class | Definition |
|---|---|
| 0 | Healthy Control (HC) |
| 1 | Early PD (H&Y 1) |
| 2 | Moderate PD (H&Y 2–3) |
| 3 | Advanced PD (H&Y 4–5) |

## Main Results

All models use the same participant-level 64/16/20 split (526 training, 132 validation and 165 test participants).

**Clinical branch — visit-level evaluation**

| Model | Balanced Accuracy | Macro F1 | Macro AUC |
|---|---:|---:|---:|
| XGBoost | 72.5% | 0.667 | 0.914 |
| LSTM-Skip | 73.6% | 0.656 | 0.915 |
| **LSTM-Skip + XGBoost** | **76.6%** | 0.664 | 0.921 |

**Participant-level comparison**

| Model | Accuracy | Balanced Accuracy | Macro F1 |
|---|---:|---:|---:|
| Imaging only | 50.9% | 55.1% | 0.453 |
| Clinical only | 78.2% | 66.4% | 0.631 |
| **Gated-attention fusion** | **72.1%** | **70.8%** | 0.619 |

Fusion improves balanced accuracy over clinical-only modelling by 4.5 percentage points, although the improvement is not statistically significant.

## Methodology

- **Clinical branch:** LSTM-Skip and XGBoost using annual clinical assessments.
- **Imaging branch:** EfficientNet-B0 with slice attention and quantitative DaTSCAN features.
- **Fusion:** Attention-gated multimodal network with class-balanced focal loss, ordinal soft targets and auxiliary modality heads.
- **Explainability:** SHAP, LSTM attention, Grad-CAM, Grad-CAM++ and LayerCAM with quantitative evaluation.

## Leakage Control

- Participant-level train, validation and test separation.
- Removal of diagnosis-related, treatment-related and label-restating features.
- Annual in-clinic visits only.
- No future clinical information.
- Preprocessing fitted on training participants only.
- Participant-grouped 5-fold cross-validation.
- Automated leakage audit.

## Repository Structure

```text
.
├── PPMI_1112.ipynb
├── README.md
└── requirements.txt
```

## How to Run

1. Open `PPMI_1112.ipynb` in Google Colab.
2. Select a GPU runtime.
3. Mount Google Drive and configure the data paths in Cell 1.
4. Run the notebook cells in order.

### Dependencies

```bash
pip install torch torchvision scikit-learn xgboost shap pydicom pandas numpy scipy matplotlib pyarrow joblib
```

## Data Access

PPMI data are available to qualified researchers under the [PPMI Data Use Agreement](https://www.ppmi-info.org/access-data-specimens/download-data).

**No PPMI data, participant identifiers, images or model checkpoints are included in this repository.**

## Limitations

- Early PD remains difficult to classify due to limited test participants.
- DaTSCAN images were acquired several years before the label visit.
- The study uses a single dataset and requires external validation.
- The test set was used for multiple analyses; this is disclosed in the accompanying paper.

## Citation

A. T. Siji, M. Prasanth, Pooja T, R. M. S. S, and Geethu S,  
"Leakage-Controlled Multimodal Staging of Parkinson's Disease from Longitudinal Clinical Assessments and DaTSCAN SPECT with Attention-Gated Fusion," 2026.

## License

Code released under the MIT License. PPMI data remain subject to the PPMI Data Use Agreement.
