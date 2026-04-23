# Runbook — End-to-End Reproduction

This runbook walks a reasonably technical reader through reproducing the Cell2Cell churn pipeline from zero, including the AWS pieces.

There are **two supported paths**:

- **Path A — Full AWS reproduction** (recommended, matches how the project was built): SageMaker notebook + S3 + RDS MySQL + Streamlit on the SageMaker notebook proxy.
- **Path B — Local-only training** (no AWS): run the notebook on your laptop to train and compare models; skip the RDS export and dashboard.

Estimated time: **30–60 min for Path A** (mostly AWS provisioning), **~10 min for Path B**.

---

## Prerequisites

### Accounts / tooling
- An AWS account with permissions to create: an S3 bucket, an RDS MySQL instance, a SageMaker notebook instance, IAM roles, and security groups.
- [AWS CLI v2](https://docs.aws.amazon.com/cli/latest/userguide/getting-started-install.html) configured with `aws configure` (for Path A).
- Python 3.10 or 3.11 (other 3.x versions will likely work but are untested).
- Git.

### Data
- `cell2cell_data.csv` — the training/validation/holdout dataset (a `Sample` column indicates the split: 1 = train, 2 = validation, 3 = prediction/holdout).
- `cell2cell_doc.csv` — the data dictionary.

These come from the standard Cell2Cell churn dataset bundled with the course. They are **not** checked into this repo.

---

## Path A — Full AWS reproduction

### 1. Clone and install

```bash
git clone https://github.com/RaymondTuo/cell2cell-churn-msba.git
cd cell2cell-churn-msba
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Create the S3 bucket and upload the data

Pick a globally unique bucket name (S3 bucket names are global). This guide uses `<YOUR_S3_BUCKET_NAME_HERE>` as a placeholder — substitute your real name everywhere.

```bash
aws s3 mb s3://<YOUR_S3_BUCKET_NAME_HERE> --region us-east-1

aws s3 cp cell2cell_data.csv s3://<YOUR_S3_BUCKET_NAME_HERE>/
aws s3 cp cell2cell_doc.csv  s3://<YOUR_S3_BUCKET_NAME_HERE>/
```

Verify:

```bash
aws s3 ls s3://<YOUR_S3_BUCKET_NAME_HERE>/
```

### 3. Provision an RDS MySQL instance

From the AWS console (easiest) or CLI, create a MySQL RDS instance:

- **Engine**: MySQL 8.x
- **Template**: Free tier or Dev/Test
- **DB instance identifier**: anything, e.g. `cell2cell-db`
- **Master username**: e.g. `admin`
- **Master password**: pick a strong password
- **Initial database name**: `cell2cell` (or whatever you'll put in `RDS_DB`)
- **Public access**: "No" if your SageMaker notebook will share the VPC; "Yes" only if you need to hit it from your laptop (not recommended for long-term use)
- **VPC security group**: create one that allows **inbound TCP on port 3306** from the source you'll connect from (the SageMaker notebook's security group for Path A, your laptop's public IP for quick testing).

Once the instance reaches **Available**, copy the **Endpoint** (looks like `cell2cell-db.xxxxxx.us-east-1.rds.amazonaws.com`) — that's your `RDS_HOST`.

> If you didn't set an initial database name, connect once with the MySQL client and run `CREATE DATABASE cell2cell;`.

### 4. Provision a SageMaker notebook instance

- **Instance type**: `ml.t3.medium` is sufficient.
- **Platform identifier**: `notebook-al2-v2` (or whatever the current Amazon Linux 2 default is).
- **IAM role**: create a new SageMaker execution role that has:
  - S3 read access to your bucket (`AmazonS3ReadOnlyAccess` works; scope tighter in production).
- **VPC** (important for RDS access): place the notebook in the **same VPC and subnet** as your RDS instance, and use a security group that RDS's inbound rule allows.
- **Root access**: enabled (easier pip/conda installs).

When the notebook reaches **InService**, click **Open JupyterLab**.

### 5. Upload the project files to the notebook

Inside JupyterLab, either:

- Use the upload button to drag in `Cell2Cell_Project_Final.ipynb`, `streamlit_app.py`, `UI Dashboard.ipynb`, `requirements.txt`, and `global-bundle.pem`, **or**
- Open a terminal tab and `git clone` this repo:

  ```bash
  cd /home/ec2-user/SageMaker
  git clone https://github.com/RaymondTuo/cell2cell-churn-msba.git
  cd cell2cell-churn-msba
  ```

### 6. Fill in configuration

Open `Cell2Cell_Project_Final.ipynb` and find the **PLATFORM CONFIGURATION** cell (Section 3 area). Replace the placeholders with your real values:

```python
S3_BUCKET    = "<YOUR_S3_BUCKET_NAME_HERE>"

RDS_HOST     = "<YOUR_RDS_ENDPOINT_HERE>"
RDS_DB       = "<YOUR_DATABASE_NAME_HERE>"     # e.g. cell2cell
RDS_USER     = "<YOUR_DB_USERNAME_HERE>"       # e.g. admin
RDS_PASSWORD = "<YOUR_DB_PASSWORD_HERE>"
```

Do the same in `streamlit_app.py` (lines ~33–37 and line ~57).

> Tip: store the password in a SageMaker lifecycle config or environment variable and read it with `os.getenv(...)` to avoid having it in your saved notebook.

### 7. Run the notebook end to end

In JupyterLab, select the `conda_python3` kernel (or whatever has pandas/sklearn pre-installed), then **Run All**.

What happens:

| Section | What runs |
|---|---|
| 1 | Imports + one-time pip install of `pymysql`, `sqlalchemy`, `statsmodels`, and (via conda) `xgboost` |
| 2–3 | Helper metrics function, SSL bundle download, load CSVs from S3 |
| 4–5 | Feature engineering, missingness flags, train/val/holdout splits |
| 6–13 | Logistic Regression — fit, predict, metrics, ROC, calibration, drivers |
| 14–15 | Best-practices summary + Random Forest |
| 16 | XGBoost |
| 17–18 | Three-model comparison + selection |
| 19 | **Export XGBoost holdout predictions to RDS** (`churn_predictions` table) |

Expected output at the end of Section 19:

```
Connected to MySQL: 8.4.x
Exported 8,000 rows to RDS table 'churn_predictions'
```

### 8. Launch the Streamlit dashboard

Open `UI Dashboard.ipynb` and run the single cell. It will:

1. `pip install streamlit pymysql sqlalchemy` (idempotent).
2. Start Streamlit on port 8501 in the background.
3. Print a URL like `https://<YOUR_SAGEMAKER_NOTEBOOK_NAME_HERE>.notebook.us-east-1.sagemaker.aws/proxy/8501/` — click it.

> The notebook has a placeholder `nb_name = "<YOUR_SAGEMAKER_NOTEBOOK_NAME_HERE>"`. Replace it with the actual name of your SageMaker notebook instance (shown in the SageMaker console), otherwise the printed URL will be wrong.

You should see the churn dashboard with summary tiles, the probability distribution, risk tiers, holdout-set performance, top-N at-risk customers, and the per-customer lookup.

### 9. Tear down (avoid surprise AWS bills)

When you're done:

```bash
# Stop (not delete) the notebook — keeps files but stops billing for compute
aws sagemaker stop-notebook-instance --notebook-instance-name <your-notebook-name>

# RDS: stop it from the console (stops for up to 7 days) or delete the instance
# S3: the bucket is cheap to keep; delete if you don't need the data
```

---

## Path B — Local-only training (no AWS)

Good for quick experimentation or if you just want to verify the models.

1. Clone the repo and install (same as Path A step 1).
2. Put `cell2cell_data.csv` and `cell2cell_doc.csv` in a local `./data/` folder.
3. Open `Cell2Cell_Project_Final.ipynb` in JupyterLab or VS Code.
4. In the **PLATFORM CONFIGURATION** cell, change:
   ```python
   PLATFORM = "local"
   ```
   The data loader (Section 3) branches on this flag and will read from local paths instead of S3.
5. **Run All**, but **stop before Section 19** (the RDS export) — or let it run, it will print a "RDS export skipped" message because `PLATFORM != "aws"`.

All plots, metrics, and model comparisons render inline in the notebook.

---

## Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `botocore.exceptions.NoCredentialsError` | AWS creds not set | Run `aws configure` or (on SageMaker) ensure the notebook's IAM role has S3 access |
| `Access Denied` on `s3.get_object` | IAM role lacks `s3:GetObject` on that bucket/key | Attach `AmazonS3ReadOnlyAccess` or a scoped policy |
| RDS export: `(2003, "Can't connect...")` | Notebook not in the RDS VPC, or security group blocks 3306 | Put the notebook in the same VPC/subnet as RDS and allow inbound 3306 from the notebook's security group |
| RDS export: `SSL connection error` | `global-bundle.pem` missing or path wrong | Run the "SSL certificate for RDS" cell to download it, or verify `RDS_SSL_CA = "./global-bundle.pem"` is correct relative to where the notebook runs |
| `Unknown database 'cell2cell'` | DB wasn't created at RDS launch | Connect once with a MySQL client and `CREATE DATABASE cell2cell;` |
| Streamlit loads but shows no data | `churn_predictions` table doesn't exist yet | Run Section 19 of the notebook first |
| Streamlit dashboard 404 via SageMaker proxy URL | `nb_name` doesn't match the notebook instance name | Update `nb_name` in `UI Dashboard.ipynb` |
| `xgboost` import error | Not installed | `pip install xgboost` (or the `conda install` used in the first notebook cell) |

---

## Manual verification checklist

After a full run you should be able to confirm:

- [ ] `cell2cell_data.csv` and `cell2cell_doc.csv` are visible in `aws s3 ls s3://<your-bucket>/`.
- [ ] `Cell2Cell_Project_Final.ipynb` runs top-to-bottom without errors.
- [ ] Section 17 prints a three-model comparison table with AUC/accuracy/lift.
- [ ] Section 19 prints `Exported 8,000 rows to RDS table 'churn_predictions'`.
- [ ] Connecting to RDS and running `SELECT COUNT(*) FROM churn_predictions;` returns `8000`.
- [ ] The Streamlit dashboard opens via the SageMaker proxy URL and renders all tabs without errors.
