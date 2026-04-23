# Cell2Cell Churn Prediction — MSBA Final Project

End-to-end churn prediction pipeline for the classic **Cell2Cell** telecom dataset, built as the final project for *Machine Learning for Business Applications* (CMU Tepper MSBA).

The project trains and compares three models — **Logistic Regression**, **Random Forest**, and **XGBoost** — picks the best performer on the validation sample, scores the holdout set, writes predictions to **AWS RDS (MySQL)**, and serves them through a **Streamlit dashboard** for business users.

---

## What's in this repo

| File | Purpose |
|---|---|
| `Cell2Cell_Project_Final.ipynb` | Main analysis notebook: data load, preprocessing, three models, comparison, RDS export |
| `streamlit_app.py` | Streamlit dashboard that reads scored predictions from RDS and (optionally) revenue from S3 |
| `UI Dashboard.ipynb` | Convenience launcher that starts the Streamlit app from a SageMaker notebook and prints the proxy URL |
| `global-bundle.pem` | AWS RDS public CA bundle used for SSL `VERIFY_IDENTITY` connections |
| `requirements.txt` | Python dependencies |
| `RUNBOOK.md` | Step-by-step end-to-end reproduction instructions (including AWS setup) |
| `.gitignore` | Ignores local venvs, caches, data files, secrets |

Data files (`cell2cell_data.csv`, `cell2cell_doc.csv`) are **not** checked in — they are loaded from an S3 bucket at runtime. See [RUNBOOK.md](./RUNBOOK.md) for how to stage them.

---

## Pipeline overview

```
┌──────────────┐     ┌──────────────────────┐     ┌──────────────────┐     ┌────────────────┐
│  S3 bucket   │ ──▶ │  SageMaker notebook  │ ──▶ │  RDS MySQL       │ ──▶ │ Streamlit app  │
│  raw CSVs    │     │  LR / RF / XGBoost   │     │  churn_          │     │  dashboard     │
│              │     │  train + score       │     │  predictions     │     │  (on SageMaker)│
└──────────────┘     └──────────────────────┘     └──────────────────┘     └────────────────┘
```

1. **Raw data** lives in S3 (`cell2cell_data.csv`, `cell2cell_doc.csv`).
2. **`Cell2Cell_Project_Final.ipynb`** loads the data, preprocesses it, trains Logistic Regression / Random Forest / XGBoost, picks the best model (XGBoost), scores the 8,000-row holdout set, and writes the scores to the RDS table `churn_predictions`.
3. **`streamlit_app.py`** reads `churn_predictions` from RDS and pulls customer revenue from S3 (optional) to present a risk dashboard with summary stats, model performance, top-N at-risk customers, and per-customer lookup.
4. **`UI Dashboard.ipynb`** is a one-cell launcher that runs the Streamlit app on port 8501 inside SageMaker and prints the notebook-proxy URL so you can open it in a browser.

---

## Quick start

### 1. Clone and install

```bash
git clone https://github.com/RaymondTuo/cell2cell-churn-msba.git
cd cell2cell-churn-msba

python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Configure credentials

Open `streamlit_app.py` and `Cell2Cell_Project_Final.ipynb` (the "PLATFORM CONFIGURATION" cell) and fill in the placeholders:

```python
RDS_HOST     = "<YOUR_RDS_ENDPOINT_HERE>"
RDS_DB       = "<YOUR_DATABASE_NAME_HERE>"
RDS_USER     = "<YOUR_DB_USERNAME_HERE>"
RDS_PASSWORD = "<YOUR_DB_PASSWORD_HERE>"
S3_BUCKET    = "<YOUR_S3_BUCKET_NAME_HERE>"
```

> Prefer environment variables for secrets in shared environments — see the ["Using environment variables" note](#using-environment-variables-recommended) below.

### 3. Re-run the pipeline end to end

Full AWS-based reproduction is documented in **[RUNBOOK.md](./RUNBOOK.md)**. The short version:

| Step | Command / Action |
|---|---|
| Upload data | `aws s3 cp cell2cell_data.csv s3://<YOUR_S3_BUCKET_NAME_HERE>/` (same for `cell2cell_doc.csv`) |
| Train + score | Open `Cell2Cell_Project_Final.ipynb` on SageMaker, **Run All** |
| Launch dashboard | Open `UI Dashboard.ipynb`, **Run All** — click the printed URL |

---

## Re-running individual stages

You don't have to run everything every time. Here's how to execute each stage in isolation.

### A. Train models only (local, no AWS)

1. Download the Cell2Cell dataset and put `cell2cell_data.csv` and `cell2cell_doc.csv` in a local `./data/` folder.
2. In the notebook's "PLATFORM CONFIGURATION" cell, set `PLATFORM = "local"` and point the loader at the local paths (the notebook already branches on `PLATFORM`).
3. Run all cells up through Section 17 ("Three-model comparison"). This produces all metrics, ROC curves, calibration plots, and driver plots without touching AWS.

### B. Score the holdout and export to RDS

1. Make sure `PLATFORM = "aws"` and the RDS config is filled in.
2. Run Section 19 ("AWS RDS export"). This writes/overwrites the `churn_predictions` table.

### C. Dashboard only (predictions already in RDS)

```bash
streamlit run streamlit_app.py --server.port 8501
```

Open http://localhost:8501. On SageMaker, use `UI Dashboard.ipynb` instead so you get the notebook proxy URL.

---

## Dashboard features

`streamlit_app.py` renders:

- **Summary tiles** — total customers, predicted churners, churn rate, model accuracy
- **Churn probability distribution** — histogram of predicted probabilities
- **Risk tier breakdown** — High / Medium / Low / Very Low buckets with counts and expected revenue at risk
- **Model performance** — confusion matrix and metrics on the holdout sample
- **Top-N at-risk customers** — sortable table of the highest-probability churners
- **Customer lookup** — per-customer drill-down by Customer ID

---

## Using environment variables (recommended)

Rather than editing credentials in source, you can set them in your shell / SageMaker environment and modify the config block to read from `os.getenv(...)`:

```python
import os
RDS_HOST     = os.getenv("RDS_HOST")
RDS_USER     = os.getenv("RDS_USER")
RDS_PASSWORD = os.getenv("RDS_PASSWORD")
RDS_DB       = os.getenv("RDS_DB", "cell2cell")
S3_BUCKET    = os.getenv("S3_BUCKET")
```

For Streamlit specifically, you can also use [`.streamlit/secrets.toml`](https://docs.streamlit.io/develop/concepts/connections/secrets-management) (already gitignored in this repo).

---

## Results at a glance

- Three models compared on the same validation split: Logistic Regression, Random Forest, XGBoost.
- **XGBoost** is selected based on AUC and top-decile lift.
- Final holdout scoring covers 8,000 customers and is written to `churn_predictions` in RDS.

Detailed metrics (accuracy, recall, precision, F1, specificity, top-10% lift), ROC/AUC, calibration by decile, and driver plots are rendered inline in `Cell2Cell_Project_Final.ipynb`.

---

## Security note

This repo uses placeholders like `<YOUR_DB_PASSWORD_HERE>` instead of real credentials. **Never commit real secrets.** If you accidentally do, rotate the credential in AWS and purge it from git history.
