# Predictive Model & Dashboard Guide

## Late-Delivery Risk Model (`o_dlv_delay > 0`)

- **Target base rate:** `29.60%` late deliveries (`1,167` late vs. `2,775` on-time/early across `3,942` shipments).
- **Features:** `14` numeric features (`legs`, `i1_hops`, `o_hops`, and stage delay offsets) plus `4` categorical station columns (`i1_dep_1_place`, `i1_rcf_1_place`, `o_dep_1_place`, `o_rcf_1_place`).

| Model | ROC-AUC | PR-AUC | F1 | Precision | Recall |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `hist_gradient_boosting` | `0.8051` | `0.6401` | `0.5736` | `0.7063` | `0.4829` |
| `logistic_regression` | `0.7706` | `0.5903` | `0.6047` | `0.5532` | `0.6667` |

## Risk Tier Calibration

- **High Risk (`prob > 0.65`):** `620` shipments (`15.73%`), mean predicted probability `0.7853`, actual late rate `96.13%`.
- **Medium Risk (`0.35 < prob <= 0.65`):** `657` shipments (`16.67%`), mean predicted probability `0.5025`, actual late rate `67.58%`.
- **Low Risk (`prob <= 0.35`):** `2,665` shipments (`67.61%`), mean predicted probability `0.1282`, actual late rate `4.77%`.

## Running the Dashboard

From the project root:

```bash
streamlit run app/app.py