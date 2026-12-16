# Diabetes prediction lab

Explore how a logistic regression classifier maps 16 inputs to a binary dataset label. The Streamlit app starts with editable example values. Select **Run prediction** to see the predicted class.

**Educational use only.** This model has no clinical validation. Neither class can diagnose or rule out diabetes. Use fictional inputs.

## Run locally

With Python 3.13 on macOS or Linux, run these commands from the repository root.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The app loads the included scaler and classifier. Training is optional. To reproduce the training run, install JupyterLab with `python -m pip install jupyterlab`, then run `jupyter lab diabetes_pred.ipynb` and execute the cells in order. The notebook overwrites both Joblib files.

## Evaluation

The notebook splits 9,538 rows using an 80/20 split and random seed 42. It fits StandardScaler on the training rows and trains logistic regression with L2 regularization and C = 0.6.

On the 1,908 held-out rows, 1,890 labels matched (99.06% accuracy). For class 1, precision was 99.84% and recall was 97.31%.

| Actual label | Predicted 0 | Predicted 1 |
| --- | ---: | ---: |
| 0 | 1,274 | 1 |
| 1 | 17 | 616 |

## Data limitations

The included `diabetes_dataset.csv` is the training source. Its original publisher, license, measurement units and category definitions are unverified. Diet type uses codes 0–2. Family history, hypertension and medication use take codes 0 or 1. The app preserves these numeric codes.

Some LDL and HDL entries are negative. The notebook retains these rows to reproduce the original model. The score describes one split of this dataset and does not establish performance on new populations.
