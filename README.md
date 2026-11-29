# Visit with Us - Wellness Tourism Package: MLOps Pipeline

An end-to-end MLOps pipeline that predicts whether a customer will buy the
**Wellness Tourism Package**, so the sales team can prioritise high-potential customers.

## Pipeline (GitHub Actions)

Every push to `main` runs `.github/workflows/pipeline.yml`:

| Job | Script | What it does |
|---|---|---|
| 1. Data registration | `src/data_register.py` | Validates the expected columns, prints a summary, records a fingerprint of the dataset |
| 2. Data preparation | `src/prep.py` | Removes unnecessary columns, fixes data errors, removes duplicates, creates a stratified train/test split (passed on as a workflow artifact) |
| 3. Model training | `src/train.py` | Tunes Random Forest and XGBoost, logs every parameter combination to MLflow, evaluates on the test set, commits the best model to `main` |

## Deployment

`app.py` is a Streamlit app that loads `model/best_model.joblib` and is deployed on
Streamlit Community Cloud. Dependencies for the deployment are listed in `requirements.txt`.

## Repository structure

```
data/tourism.csv               raw dataset
src/                           pipeline scripts
model/                         best model + metrics (committed by the pipeline)
app.py                         Streamlit app
requirements.txt               deployment dependencies
requirements-pipeline.txt      pipeline dependencies
.github/workflows/pipeline.yml GitHub Actions workflow
```
