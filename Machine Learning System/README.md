# 🧠 Machine Learning System

An end-to-end MLOps pipeline that classifies applicants in the UCI Statlog (German Credit Data) dataset as good or bad credit risks, from reproducible preprocessing and tracked Random Forest training to CI image publishing and Prometheus/Grafana-monitored Flask inference.

![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![scikit-learn 1.5.2](https://img.shields.io/badge/scikit--learn-1.5.2-F7931E?logo=scikitlearn&logoColor=white)
![MLflow 2.19.0](https://img.shields.io/badge/MLflow-2.19.0-0194E2?logo=mlflow&logoColor=white)
![Flask 3.1.0](https://img.shields.io/badge/Flask-3.1.0-000000?logo=flask&logoColor=white)
![Docker Compose](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)
![GitHub Actions](https://img.shields.io/badge/GitHub%20Actions-CI-2088FF?logo=githubactions&logoColor=white)
![Prometheus v3.7.3](https://img.shields.io/badge/Prometheus-v3.7.3-E6522C?logo=prometheus&logoColor=white)
![Grafana 12.2.0](https://img.shields.io/badge/Grafana-12.2.0-F46800?logo=grafana&logoColor=white)

<sub>Badge versions are the pins used by the CI workflow and the serving image. <code>Building Model/requirements.txt</code> records a different set; see <a href="#-quick-start">Quick start</a>.</sub>

> [!NOTE]
> **Reviewed from source.** This README is based on a static review of the shipped scripts, CSVs, evaluation artifacts, model metadata and workflow/service configuration. The commands below follow from that source and were **not executed** while preparing this document. Screenshots are treated as historical records of what was captured, not as evidence of the current state of any external service.

**Contents:** [Overview](#-overview) · [Layout](#-repository-layout) · [Data](#-dataset-and-preprocessing) · [Training](#-training-and-experiment-tracking) · [Results](#-holdout-results) · [Quick start](#-quick-start) · [CI](#-ci-and-image-publishing) · [Serving and monitoring](#-serving-and-monitoring) · [Evidence](#-captured-evidence) · [Setup notes](#-archive-setup-notes) · [Provenance](#-provenance-and-license)

---

## 🧭 Overview

**Task.** Binary classification of loan applicants from 20 attributes (7 numeric, 13 categorical). The target `credit_risk` is `0` for good risk and `1` for bad risk. Bad risk is the positive class, so precision, recall and F1 refer to class `1` unless stated otherwise.

**Workflow.** Each top-level folder holds one stage:

1. **Experiment Output** — exploratory analysis and preprocessing turn the raw file into a stratified 800/200 split with 61 encoded features.
2. **Building Model** — a Random Forest baseline and a grid-searched Random Forest are tracked in MLflow, either locally or on DagsHub.
3. **Workflow-CI** — GitHub Actions runs the MLflow project, checks the logged model, uploads it as a workflow artifact, builds a serving image and pushes it to Docker Hub.
4. **Monitoring and Logging** — Flask serves a supplied MLflow model; Prometheus scrapes inference and health-check metrics; Grafana visualizes them and sends alerts.

```mermaid
flowchart TD
    raw["Raw CSV<br/>1,000 × 21"] --> prep["Preprocessing<br/>automate.py"]
    prep --> csv["train.csv / test.csv<br/>61 features + target"]
    csv --> train["Standalone training<br/>modelling.py<br/>modelling_tuning.py"]
    csv --> ci["CI: mlflow run<br/>MLProject"]
    train --> track["MLflow tracking<br/>local or DagsHub"]
    ci --> gha["Actions artifact"]
    ci --> img["Docker image"]
    img --> hub["Docker Hub"]
    csv -. "same 61-column schema" .-> bundle["Supplied MLflow model<br/>Additional file/model"]
    bundle --> api["Flask inference<br/>7.inference.py"]
    exp["Health exporter<br/>3.prometheus_exporter.py"] -. "GET /health" .-> api
    api -- "metrics :8001" --> prom["Prometheus"]
    exp -- "metrics :8000" --> prom
    prom --> graf["Grafana<br/>dashboards and alerts"]
```

The same prepared CSVs are copied into each stage folder (identical SHA-256; see [Dataset and preprocessing](#-dataset-and-preprocessing)). The supplied serving model is its own bundle. Its signature matches the prepared CSV columns, but the archive does not record which run produced it (see [Models at a glance](#models-at-a-glance)).

---

## 📁 Repository layout

```text
Machine Learning System/
├── README.md
├── Experiment Output/
│   ├── credit_scoring_raw.csv                 # raw German Credit data, no header
│   └── preprocessing/
│       ├── Experiment_German Credit Data.py   # EDA + preprocessing (# %% cell script)
│       ├── automate.py                        # CLI preprocessing pipeline
│       └── credit_scoring_preprocessing/      # train.csv (800) · test.csv (200)
├── Building Model/
│   ├── modelling.py                           # baseline RF + MLflow autolog
│   ├── modelling_tuning.py                    # GridSearchCV RF + manual logging
│   ├── requirements.txt · DagsHub.txt
│   ├── credit-scoring_preprocessing/          # copy of train.csv / test.csv
│   ├── artifacts/                             # metrics, report, plots, estimator.html
│   └── screenshot_dashboard.jpg · screenshot_artifact (skilled).png
├── Workflow-CI/                               # intended repository root for CI
│   ├── .github/workflows/main.yml
│   ├── README.md
│   └── MLProject/
│       ├── MLProject · conda.yaml · modelling.py · DockerHub.txt
│       └── credit_scoring_preprocessing/      # copy of train.csv / test.csv
└── Monitoring and Logging/
    ├── 7.inference.py · 3.prometheus_exporter.py
    ├── Dockerfile · docker-compose.yml
    ├── 2.prometheus.yml                       # identical to Prometheus/prometheus.yml
    ├── Prometheus/prometheus.yml
    ├── Grafana/provisioning/datasources/prometheus.yml
    ├── Additional file/model/                 # MLflow model bundle
    └── Serving proof/ · Prometheus monitoring evidence/
        Grafana monitoring evidence/ · Grafana alerting evidence/
```

| Stage | Entry point | Purpose |
| --- | --- | --- |
| Preprocessing | [`automate.py`](Experiment%20Output/preprocessing/automate.py) | Raw CSV → scaled and encoded `train.csv` / `test.csv` |
| EDA | [`Experiment_German Credit Data.py`](Experiment%20Output/preprocessing/Experiment_German%20Credit%20Data.py) | Data quality checks, plots, and the same preprocessing steps |
| Baseline | [`modelling.py`](Building%20Model/modelling.py) | 100-tree Random Forest with `mlflow.sklearn.autolog()` |
| Tuning | [`modelling_tuning.py`](Building%20Model/modelling_tuning.py) | 5-fold grid search, manual metric and artifact logging |
| CI | [`main.yml`](Workflow-CI/.github/workflows/main.yml) · [`MLProject`](Workflow-CI/MLProject/MLProject) | Train → verify → package → build → smoke test → publish |
| Serving | [`7.inference.py`](Monitoring%20and%20Logging/7.inference.py) | Flask API and Prometheus metrics for the supplied model |
| Health exporter | [`3.prometheus_exporter.py`](Monitoring%20and%20Logging/3.prometheus_exporter.py) | Polls `/health` and exports availability metrics |
| Stack | [`docker-compose.yml`](Monitoring%20and%20Logging/docker-compose.yml) | Inference, exporter, Prometheus and Grafana services |

---

## 🧾 Dataset and preprocessing

The EDA script identifies the data as the **Statlog (German Credit Data)** set from the UCI Machine Learning Repository, provided by Prof. Hofmann and donated on 16 November 1994 (original symbolic file `german.data`).

| Property | Value |
| --- | --- |
| Raw file | [`Experiment Output/credit_scoring_raw.csv`](Experiment%20Output/credit_scoring_raw.csv), no header row; the code assigns the 21 column names |
| Observations | 1,000 |
| Raw predictors | 20: 7 numeric, 13 categorical (coded `A11` … `A202`) |
| Raw label | `target`: `1` = good (700), `2` = bad (300) |
| Missing values / duplicate rows | 0 / 0 in the shipped file; both scripts also check |

**Numeric predictors:** `duration_months`, `credit_amount`, `installment_rate`, `residence_since`, `age_years`, `existing_credits`, `num_dependents`.
**Categorical predictors:** `checking_status`, `credit_history`, `purpose`, `savings_status`, `employment_since`, `personal_status_sex`, `other_debtors`, `property_type`, `other_installment_plans`, `housing`, `job`, `telephone`, `foreign_worker`.

### Pipeline (`automate.py`)

| Step | Function | Behaviour |
| --- | --- | --- |
| 1 | `load_raw_data` | Reads the headerless CSV with the 21 assigned names |
| 2 | `encode_target` | Maps `target` {1 → 0, 2 → 1} into `credit_risk` and drops `target` |
| 3 | `clean_data` | Drops duplicate rows; raises `ValueError` if any value is missing |
| 4 | `identify_feature_types` | 7 numeric columns; all remaining predictors are categorical |
| 5 | `split_data` | `train_test_split(test_size=0.20, stratify=target, random_state=42)` → 800 / 200 rows, 30 % bad in each (240 / 60) |
| 6 | `build_preprocessor`, `transform_features` | `ColumnTransformer`: `StandardScaler` on numeric, `OneHotEncoder(handle_unknown="ignore", sparse_output=False)` on categorical; **fitted on the training split only**, then applied to the test split |
| 7 | `assemble_dataset`, `save_datasets` | Writes `train.csv` and `test.csv` with 61 features plus `credit_risk`, no index |

The 61 features are the 7 standardized numerics followed by 54 one-hot columns named `<column>_<code>` (for example `checking_status_A11`). The EDA script runs the same steps, adds a target bar chart, histograms, boxplots, categorical count plots and a correlation heatmap, and asserts that the outputs contain no missing values. It uses `# %%` cell markers, so it can run as a plain script or cell by cell in editors that support that format.

> [!IMPORTANT]
> The fitted `ColumnTransformer` is not persisted. The served model accepts only the 61 encoded columns, so scoring raw applications requires re-fitting the transformer on the same training split (deterministic with `random_state=42`) or persisting it in a future revision.

**Integrity.** All three copies of the prepared data are byte-identical:

| File | SHA-256 | Shape |
| --- | --- | --- |
| `train.csv` | `8fd71949a3aba33680f3d7f3f42299e3c7d5c49f7e048d53233010c298b1c291` | 800 × 62 |
| `test.csv` | `c589c928d81f0f964ef9110824e74b2cba4f0d2b635b6c70b4015f8bb289ad78` | 200 × 62 |

---

## 🧪 Training and experiment tracking

### Training scripts

| Script | Estimator | Tracking target | Logged |
| --- | --- | --- | --- |
| [`Building Model/modelling.py`](Building%20Model/modelling.py) | `RandomForestClassifier(n_estimators=100, random_state=42)` | `MLFLOW_TRACKING_URI`, default `http://127.0.0.1:5000/`; experiment `Credit Scoring - Basic (Autolog)`, run `random_forest_basic` | `mlflow.sklearn.autolog()` output; test accuracy is written to the console log |
| [`Building Model/modelling_tuning.py`](Building%20Model/modelling_tuning.py) | `GridSearchCV(RandomForestClassifier(random_state=42), cv=5, scoring="f1", n_jobs=-1)` | DagsHub-hosted MLflow (default) or a local URI; experiment `Credit Scoring - Tuning (Manual)`, run `random_forest_tuned` | Best parameters, `cv_folds`, `scoring`, `n_features`, `best_cv_f1`, six test metrics, the model, and seven artifact files |
| [`Workflow-CI/MLProject/modelling.py`](Workflow-CI/MLProject/modelling.py) | `RandomForestClassifier(n_estimators=100, random_state=42)` | `MLFLOW_TRACKING_URI`, default `file:./mlruns`; experiment from `MLFLOW_EXPERIMENT_NAME`, default `Credit Scoring - CI` | `model_type`, `n_estimators`, `random_state`; test accuracy, precision, recall, F1; `evaluation/classification_report.txt`, `evaluation/confusion_matrix.csv`; the model with `input_example=X_train.head(1)` |

**Tuning grid.** `n_estimators ∈ {100, 200}`, `max_depth ∈ {None, 10, 20}`, `min_samples_split ∈ {2, 5}`: 12 candidates × 5 folds = 60 fits on the training split. The saved [`estimator.html`](Building%20Model/artifacts/estimator.html) records the selected model as `RandomForestClassifier(max_depth=20, n_estimators=200, random_state=42)`, with `min_samples_split` at its default of 2. The test split is used only after selection.

**Tracking options in `modelling_tuning.py`:**

| Variable | Default in code | Effect |
| --- | --- | --- |
| `USE_DAGSHUB` | `true` | `1`/`true`/`yes` calls `dagshub.init(repo_owner, repo_name, mlflow=True)`; any other value uses `MLFLOW_TRACKING_URI` |
| `DAGSHUB_REPO_OWNER` | angle-bracket placeholder string | Set this to your DagsHub user or organization |
| `DAGSHUB_REPO_NAME` | angle-bracket placeholder string | Set this to the DagsHub repository name |
| `MLFLOW_TRACKING_URI` | `http://127.0.0.1:5000/` | Used when DagsHub is disabled |

**Artifacts logged by the tuned run** (saved copies in [`Building Model/artifacts`](Building%20Model/artifacts)): `estimator.html`, `metric_info.json`, `training_confusion_matrix.png`, `roc_curve.png`, `precision_recall_curve.png`, `feature_importance.png` and `classification_report.txt`.

### Models at a glance

| Model | Defined in | Configuration | Evidence in the archive |
| --- | --- | --- | --- |
| Baseline | `Building Model/modelling.py` | 100 trees, `random_state=42` | Experiment-list screenshot only; no saved metrics |
| **Tuned** | `Building Model/modelling_tuning.py` | 200 trees, `max_depth=20` (selected by CV F1) | `Building Model/artifacts/` (the results below) |
| CI | `Workflow-CI/MLProject/modelling.py` | 100 trees, `random_state=42` | Workflow configuration only; no run outputs |
| Serving bundle | `Monitoring and Logging/Additional file/model/` | See below | `MLmodel`, examples, `model.pkl` |

**Serving bundle metadata.** According to [`MLmodel`](Monitoring%20and%20Logging/Additional%20file/model/MLmodel), the bundle has `python_function` and `sklearn` flavors and was saved with MLflow 2.19.0, scikit-learn 1.5.2 (cloudpickle) and Python 3.12.16. It records run `bdae85f918e6452d97e9877d021aa22f`, creation time `2026-11-06 09:21:13 UTC`, a signature of 61 required `double` inputs, and a `long` output. A static read of the pickle's opcode stream, without loading it, shows a fitted `RandomForestClassifier` with `n_estimators=100`, `max_depth=None`, `random_state=42` and `n_features_in_=61`. Its input example is identical to the first row of `train.csv`.

That configuration and input example match the CI script, not the tuned model. **The tuned metrics below do not describe the serving bundle**, and the archive contains no evaluation output for the bundle.

---

## 📊 Holdout results

Scope: the **tuned run**, evaluated on the 200-row test split (140 good, 60 bad), using the default `predict()` decision rule. Sources: [`metric_info.json`](Building%20Model/artifacts/metric_info.json) and [`classification_report.txt`](Building%20Model/artifacts/classification_report.txt). The values below were checked against both files and the confusion-matrix counts.

| Metric | Saved holdout value |
| --- | ---: |
| Accuracy | 0.7600 |
| ROC AUC | 0.7897 |
| Precision, bad risk | 0.6579 |
| Recall, bad risk | 0.4167 |
| F1, bad risk | 0.5102 |
| Log loss | 0.4944 |

| Class | Precision | Recall | F1 | Support |
| --- | ---: | ---: | ---: | ---: |
| good (0) | 0.78 | 0.91 | 0.84 | 140 |
| bad (1) | 0.66 | 0.42 | 0.51 | 60 |
| macro avg | 0.72 | 0.66 | 0.68 | 200 |
| weighted avg | 0.75 | 0.76 | 0.74 | 200 |

| | Predicted good | Predicted bad |
| --- | ---: | ---: |
| **Actual good (140)** | 127 | 13 |
| **Actual bad (60)** | 35 | 25 |

**Reading the results**

- The tuned model **detected 25 of 60 bad-risk applicants and missed 35**, classifying them as good. It flagged 13 of 140 good applicants (9.3 %) as bad.
- Accuracy of 0.76 is 6 points above the 0.70 obtained by always predicting good.
- ROC AUC 0.79 and average precision 0.65 (as shown on the plots) indicate ranking signal that a lower decision threshold could convert into higher recall. No alternative threshold was evaluated.
- **Cost view.** The UCI dataset documentation specifies a cost matrix in which classifying a bad customer as good costs 5 and classifying a good customer as bad costs 1. Applied to these counts, the model's total cost is 35 × 5 + 13 × 1 = 188, or 0.94 per applicant. Rejecting every applicant would cost 140 and approving every applicant 300. For that matrix the Bayes decision rule flags an applicant as bad when P(bad) > 1/6, assuming calibrated probabilities. This was computed for this README and is not part of the shipped pipeline.
- **Uncertainty.** These are single-split estimates. Approximate 95 % Wilson intervals, computed from the counts above: bad-risk recall 0.30–0.54; accuracy 0.70–0.81.
- **Feature importance.** [`feature_importance.png`](Building%20Model/artifacts/feature_importance.png) ranks `credit_amount`, `duration_months` and `age_years` highest. These are impurity-based importances, which tend to favor continuous features.

<table>
  <tr>
    <td align="center" width="33%"><img src="Building%20Model/artifacts/roc_curve.png" alt="ROC curve of the tuned Random Forest on the 200-row test split, bowing above the diagonal, with the legend reporting AUC = 0.79" width="100%"></td>
    <td align="center" width="33%"><img src="Building%20Model/artifacts/precision_recall_curve.png" alt="Precision-recall curve for the bad-risk class on the test split; precision falls from 1.0 at low recall to about 0.3 at full recall, with the legend reporting AP = 0.65" width="100%"></td>
    <td align="center" width="33%"><img src="Building%20Model/artifacts/training_confusion_matrix.png" alt="Holdout confusion matrix: 127 good predicted good, 13 good predicted bad, 35 bad predicted good, 25 bad predicted bad" width="100%"></td>
  </tr>
  <tr>
    <td align="center"><sub><b>ROC curve</b> — tuned run, test split (n = 200), AUC = 0.79.</sub></td>
    <td align="center"><sub><b>Precision–recall curve</b> — bad-risk class, test split, AP = 0.65.</sub></td>
    <td align="center"><sub><b>Holdout confusion matrix</b> — test split (n = 200). Despite the <code>training_</code> filename, <code>modelling_tuning.py</code> builds it from <code>y_test</code> and <code>y_pred</code>.</sub></td>
  </tr>
</table>

---

## 🏁 Quick start

All commands use bash syntax and start from the `Machine Learning System` folder unless a step says otherwise. Steps marked **Path adjustment required** depend on the folder-name differences described in [Archive setup notes](#-archive-setup-notes).

### Requirements by stage

| Stage | Working directory | Python and packages | Source of the requirement |
| --- | --- | --- | --- |
| Preprocessing | `Experiment Output/preprocessing` | pandas, numpy, scikit-learn ≥ 1.2 (`sparse_output`); add matplotlib and seaborn for the EDA script | Script imports; no pinned file ships for this stage |
| Training | `Building Model` | `mlflow==2.19`, `scikit-learn==1.9.0`, `pandas==2.3.3`, `numpy==2.5.2`, `matplotlib==3.9.2`, `dagshub==0.7.1` | [`requirements.txt`](Building%20Model/requirements.txt) |
| CI project | `Workflow-CI` | Python 3.12; `mlflow==2.19.0`, `scikit-learn==1.5.2`, `pandas==2.2.3`, `numpy==2.1.3`, `scipy==1.14.1`, `matplotlib==3.9.2`, `cloudpickle==3.1.0` | [`conda.yaml`](Workflow-CI/MLProject/conda.yaml) and `main.yml` |
| Monitoring | `Monitoring and Logging` | Docker with Compose v2; the image uses `python:3.12-slim` with the CI pins plus `flask==3.1.0`, `prometheus-client==0.21.1`, `requests==2.32.3` | [`Dockerfile`](Monitoring%20and%20Logging/Dockerfile), [`docker-compose.yml`](Monitoring%20and%20Logging/docker-compose.yml) |

> [!NOTE]
> The training pins differ from the CI and serving pins and were not install-tested in this review. The captured MLflow screenshots show MLflow 3.x user interfaces. If the training pins do not resolve, the CI pins are the only complete Python environment specified in the archive; install `dagshub` with them only if you use DagsHub tracking.

### 1. Create an environment

```bash
cd "Machine Learning System"
python3.12 -m venv .venv
source .venv/bin/activate
```

### 2. Rebuild the prepared data (optional)

The prepared CSVs already ship with the archive. To regenerate them into a separate folder, using the supported `--input` and `--output` flags:

```bash
cd "Experiment Output/preprocessing"
python -m pip install pandas numpy scikit-learn
python automate.py --input "../credit_scoring_raw.csv" --output "rebuilt_preprocessing"
sha256sum "rebuilt_preprocessing/train.csv" "credit_scoring_preprocessing/train.csv"
```

`--test-size` (default `0.20`) and `--random-state` (default `42`) are also available. Log messages are in Indonesian. Writing to the default `--output` (`credit_scoring_preprocessing`) overwrites the shipped files, and so does running the EDA script from this folder. Whether the rebuilt files are byte-identical to the shipped ones depends on library versions and was not tested here.

### 3. Point the training scripts at the packaged data

> **Path adjustment required.** The training scripts look for `namadataset_preprocessing/` in the working directory, the script directory or its parent.

```bash
cd "Building Model"
cp -r "credit-scoring_preprocessing" "namadataset_preprocessing"
python -m pip install -r requirements.txt
```

### 4. Train the baseline

```bash
# Option A: the default URI expects a tracking server
mlflow server --host 127.0.0.1 --port 5000     # terminal 1
python modelling.py                            # terminal 2, in "Building Model"

# Option B: local file store, no server
MLFLOW_TRACKING_URI="file:./mlruns" python modelling.py
```

### 5. Train the tuned model

```bash
# Local tracking
USE_DAGSHUB=false MLFLOW_TRACKING_URI="file:./mlruns" python modelling_tuning.py

# DagsHub-hosted MLflow
export DAGSHUB_USER_TOKEN="<your-dagshub-token>"   # optional; otherwise dagshub.init starts an OAuth login
USE_DAGSHUB=true \
DAGSHUB_REPO_OWNER="<your-dagshub-username>" \
DAGSHUB_REPO_NAME="<your-dagshub-repo>" \
python modelling_tuning.py
```

`DAGSHUB_USER_TOKEN` is read by the DagsHub client, not by the script itself.

### 6. Run the MLflow project the way CI does

> **Path adjustment required.** `Workflow-CI` is the project root; the workflow and script expect `MLProject/namadataset_preprocessing/`.

```bash
cd Workflow-CI
cp -r "MLProject/credit_scoring_preprocessing" "MLProject/namadataset_preprocessing"
python -m pip install cloudpickle==3.1.0 matplotlib==3.9.2 mlflow==2.19.0 \
  numpy==2.1.3 pandas==2.2.3 scikit-learn==1.5.2 scipy==1.14.1
MLFLOW_TRACKING_URI="file://$PWD/mlruns" MLFLOW_EXPERIMENT_NAME="Credit Scoring - CI" \
  mlflow run MLProject --env-manager local --experiment-name "Credit Scoring - CI"
```

As in CI, use an absolute file-store URI, because the project command runs inside `MLProject/`.

### 7. Start the serving and monitoring stack

> **Path adjustment required.** First apply the three Compose mount edits in [Archive setup notes](#-archive-setup-notes), and move the Grafana admin and SMTP settings to environment variables as shown there.

```bash
cd "Monitoring and Logging"
printf 'MLFLOW_MODEL_URI=file:///app/model\nMODEL_VERSION=local\n' > .env
docker compose up -d --build

curl -f http://localhost:8080/ping
curl -f http://localhost:8080/health
curl -f -X POST http://localhost:8080/invocations \
  -H "Content-Type: application/json" \
  --data @"Additional file/model/serving_input_example.json"
curl -s http://localhost:8001/metrics | grep '^credit_'
```

Then open Prometheus at `http://localhost:9090/targets` and Grafana at `http://localhost:3000`.

---

## 🚀 CI and image publishing

**Project root.** [`Workflow-CI`](Workflow-CI) is the intended repository root. GitHub runs workflows only from `.github/workflows/` at the repository root, and every relative path in `main.yml` (`MLProject`, `MLProject/namadataset_preprocessing/test.csv`, `release/`) resolves from there.

**Triggers and scope.**

- `push` to `main` that changes `MLProject/**` or `.github/workflows/main.yml`
- `workflow_dispatch` (manual run)
- One job, `train-build-publish`, on `ubuntu-latest` with a 30-minute timeout and `permissions: contents: read`

| Setting | Value |
| --- | --- |
| `PYTHON_VERSION` | `3.12` |
| `PROJECT_DIR` / `DATA_DIR` | `MLProject` / `MLProject/namadataset_preprocessing` |
| `EXPERIMENT_NAME` | `Credit Scoring - CI` |
| `IMAGE_NAME` | `credit-scoring-model` |
| `SERVING_PORT` | `5005` (host side of the smoke test) |
| Tracking store | `file://${{ runner.temp }}/mlruns`, not persisted |

| # | Step | Configured behaviour |
| ---: | --- | --- |
| 1 | Check out, set up Python | `actions/checkout@v4`, `actions/setup-python@v5` |
| 2 | Install dependencies | Pinned pip install (see [Requirements by stage](#requirements-by-stage)) |
| 3 | Validate prepared dataset | Fails if `train.csv` or `test.csv` is missing or empty, or lacks `credit_risk` |
| 4 | Train with MLflow Project | `mlflow run MLProject --env-manager local --experiment-name … --run-name ci-<run id>` |
| 5 | Resolve trained model | Latest `FINISHED` run → `run_id`, `model_uri = runs:/<run_id>/model` |
| 6 | Verify and package | Loads the model with `mlflow.pyfunc` and **fails if hold-out accuracy < 0.50**; writes `verification.json`; downloads the model, checks `MLmodel`, reloads it and checks the prediction count; creates `model.tar.gz` and `SHA256SUMS` |
| 7 | Upload artifact | `actions/upload-artifact@v4`, name `credit-scoring-model-<commit SHA>`, folder `release/`, retained 30 days |
| 8 | Build image | `mlflow models build-docker --model-uri runs:/<run_id>/model --name credit-scoring-model:<commit SHA> --env-manager local` |
| 9 | Smoke test | `docker run -p 127.0.0.1:5005:8080`, polls `GET /ping` up to 30 × 2 s, then prints logs and removes the container |
| 10 | Log in and push | `docker/login-action@v3`; pushes `docker.io/<DOCKERHUB_USERNAME>/credit-scoring-model:<commit SHA>` and `:latest`, reads the digest and writes a job summary |

**Repository secrets (placeholders):**

| Secret | Value |
| --- | --- |
| `DOCKERHUB_USERNAME` | `<your-dockerhub-namespace>` |
| `DOCKERHUB_TOKEN` | `<dockerhub-access-token-with-read-write-scope>` |

**Run evidence.** The table above describes the workflow *configuration*. The archive contains no GitHub Actions log, job summary or downloaded workflow artifact, so the status of any CI run cannot be confirmed from it. The related historical evidence is limited to the following:

- [`Workflow-CI/MLProject/DockerHub.txt`](Workflow-CI/MLProject/DockerHub.txt) records the Docker Hub repository `hartadewan99/credit-scoring-model`.
- A terminal capture in `Monitoring and Logging/Serving proof/` shows a local container from `hartadewan99/credit-scoring-model:latest` running with host port 5005 mapped to 8080. The next capture begins with `OK`, consistent with the `/ping` response.

These records show that the image existed in that namespace when captured. They do not show which run built it.

> [!NOTE]
> [`Workflow-CI/README.md`](Workflow-CI/README.md) describes a broader release-based design (`ci.yml`, GitHub Releases, `manifest.json`, `ci/` helper scripts, newer action versions, `contents: write`). None of that is present in `main.yml` or in this archive, and the SHA-256 values it lists differ from the shipped CSVs. This README follows `main.yml`.

---

## 📡 Serving and monitoring

### Inference API (`7.inference.py`)

At startup the service loads `mlflow.pyfunc.load_model(MLFLOW_MODEL_URI)`; the variable is required. Flask listens on `0.0.0.0:8080` and the Prometheus client on port 8001.

| Method | Path | Response |
| --- | --- | --- |
| `GET` | `/ping` | `OK` (200) |
| `GET` | `/health` | `{"status": "ok", "model": "<MLFLOW_MODEL_URI>"}` (200); increments the health-check counter |
| `POST` | `/invocations` | `{"predictions": [...]}` with `0` = good and `1` = bad. Returns 400 `{"error": ...}` for a malformed or empty `dataframe_split` and 500 `{"error": "inference failed"}` for any other exception |

**Payload.** `POST /invocations` expects MLflow's `dataframe_split` layout, with the 61 encoded columns in signature order (all `double`, all required):

```json
{
  "dataframe_split": {
    "columns": ["duration_months", "credit_amount", "...", "foreign_worker_A202"],
    "data": [[1.2896, 1.9258, "...", 0.0]]
  }
}
```

<sub>The JSON above is abbreviated for display. A complete one-row payload ships as <a href="Monitoring%20and%20Logging/Additional%20file/model/serving_input_example.json"><code>serving_input_example.json</code></a>; send it with the <code>curl</code> command in <a href="#7-start-the-serving-and-monitoring-stack">Quick start step 7</a>.</sub>

To score several holdout rows, run this from `Monitoring and Logging` (the path points to a shipped file):

```python
import pandas as pd
import requests

df = pd.read_csv("../Workflow-CI/MLProject/credit_scoring_preprocessing/test.csv")
X = df.drop(columns=["credit_risk"])
payload = {"dataframe_split": {"columns": list(X.columns), "data": X.head(5).values.tolist()}}
print(requests.post("http://localhost:8080/invocations", json=payload, timeout=10).json())
```

### Services and ports

| Service | Build / image | Host → container | Role |
| --- | --- | --- | --- |
| `inference` | `Dockerfile`, `python 7.inference.py` | `8080 → 8080` | Flask serving |
| `inference` | same container | `8001 → 8001` | Inference metrics |
| `exporter` | `Dockerfile`, `python 3.prometheus_exporter.py` | `8000 → 8000` | Health exporter metrics; polls `http://inference:8080/health` every 5 s |
| `prometheus` | `prom/prometheus:v3.7.3` | `9090 → 9090` | Scrapes `inference:8001` and `exporter:8000` every 5 s; 7-day retention |
| `grafana` | `grafana/grafana:12.2.0` | `3000 → 3000` | Dashboards, alerting, SMTP notifications |
| CI smoke test (not Compose) | Image built by `mlflow models build-docker` | `127.0.0.1:5005 → 8080` | `/ping` check inside the workflow |

Grafana provisioning ([`Grafana/provisioning/datasources/prometheus.yml`](Monitoring%20and%20Logging/Grafana/provisioning/datasources/prometheus.yml)) defines a default datasource named `Prometheus` (uid `prometheus`, `http://prometheus:9090`). **Dashboards and alert rules are not provisioned or exported in the archive**; they exist only as screenshots.

### What the code measures

| Metric | Type | Labels | Emitted by | Meaning |
| --- | --- | --- | --- | --- |
| `credit_inference_requests_total` | Counter | `method`, `endpoint`, `status` | inference | `/invocations` calls |
| `credit_inference_errors_total` | Counter | `endpoint`, `error_type` | inference | Failed invocations by exception type |
| `credit_inference_latency_seconds` | Histogram | `endpoint` | inference | Invocation latency, buckets from 5 ms to 5 s |
| `credit_inference_input_rows_total` | Counter | — | inference | Rows received |
| `credit_inference_input_rows_per_request` | Histogram | — | inference | Rows per request, buckets from 1 to 1,000 |
| `credit_inference_predictions_total` | Counter | `prediction` | inference | Predictions by class label |
| `credit_model_loaded` | Gauge | — | inference | Set to 1 after the model loads |
| `credit_model_info` | Gauge | `model_uri`, `model_version` | inference | Model metadata (value 1) |
| `credit_inference_health_checks_total` | Counter | — | inference | `/health` calls |
| `credit_serving_up` | Gauge | — | exporter | 1 if `/health` answered within 2 s, else 0 |
| `credit_serving_checks_total` | Counter | — | exporter | Health checks performed |
| `credit_serving_check_failures_total` | Counter | — | exporter | Failed health checks |
| `credit_serving_check_latency_seconds` | Histogram | — | exporter | Health-check latency, buckets from 10 ms to 5 s |

Behaviour worth knowing when building dashboards:

- Only `/invocations` increments the request counter.
- A request rejected with HTTP 400 is still counted with `status="500"`, because the label is updated only on success. Use `credit_inference_errors_total` to separate client and server errors.
- `credit_model_loaded` is never set to 0. A failed model load stops the process, which `credit_serving_up` detects.

---

## 🔎 Captured evidence

The screenshots are historical records from the original working environment. The Prometheus graphs are dated 4 November 2026. They show what was observed at capture time, not the current state. Several captures contain a personal email address, browser profile and bookmarks, or local user and path names, so this section summarizes them instead of embedding them.

| Folder | What the captures show |
| --- | --- |
| `Building Model/` | Local MLflow UI (version 3.15.1) listing the experiment `Credit Scoring - Basic (Autolog)`, created 13 August 2026. A DagsHub-hosted MLflow page (UI 3.5.1) for `Credit Scoring - Tuning (Manual)` › Models › `model`, listing `MLmodel`, `conda.yaml`, `model.skops`, `python_env.yaml` and `requirements.txt`. The tuned run's logged model was therefore serialized with skops, unlike the serving bundle's `model.pkl`, and the run-level artifact files are not visible in that capture |
| `Monitoring and Logging/Serving proof/` | `docker ps` showing the Docker Hub image on port 5005; `GET /health` on port 8080 returning `{"model":"file:///app/model","status":"ok"}`; a 5-row `POST /invocations` from `test.csv` returning `{'predictions': [0, 0, 1, 0, 0]}` |
| `Monitoring and Logging/Prometheus monitoring evidence/` | Both scrape targets (`inference:8001`, `exporter:8000`) `UP`; `credit_serving_up` rising to 1; health-check p95 latency of roughly 0.02–0.04 s; inference p95 latency falling from about 0.48 s to 0.05 s; a request-rate graph near zero at capture time |
| `Monitoring and Logging/Grafana monitoring evidence/` | One time-series panel titled **"New panel"** with 13 series: request rate, p95 inference latency, prediction rate, p95 rows per request, model loaded, model info, serving up, health-check p95 latency, process memory for both services, and three label-only series. Cropped per-metric captures (17:15–17:29) show a burst of about one minute — around 0.4 requests/s and 2 rows/s, consistent with 5-row requests — with model loaded, model info and serving up constant at 1, health checks at 0.2/s, and zero failures |
| `Monitoring and Logging/Grafana alerting evidence/` | Two alert rules and their email notifications, described below |

**Alert rules** (Grafana folder `6.bukti alerting Grafana`, "alerting evidence"):

- **`error rate tinggi`** ("high error rate") evaluates `histogram_quantile(0.95, sum by(le) (rate(credit_inference_latency_seconds_bucket[5m])))`, reduced with *Last*, firing when the value **is above 1**. It is a p95-latency threshold of 1 s and does not query `credit_inference_errors_total`. The capture `notification_error_rate.png` is a **DatasourceNoData** notification (`[FIRING:1] DatasourceNoData … error rate tinggi critical`): it fired because the query returned no data, not because the threshold was crossed.
- **`serving mati`** ("serving down") evaluates `min(credit_serving_up)`, reduced with *Last*, firing when the value **is below 1**. The capture `notification_serving_down.png` shows `[FIRING:1] serving mati (critical)` with values `A=1 B=1 C=0`. So `credit_serving_up` was 1 in the evaluation shown, and the capture records an email delivery rather than an observed outage.

The `credit_model_info` series in the Grafana legend carries `model_uri="file:///app/model"` and `model_version="c122f8e08ecd4293932062ecea638555"`. That version label differs from the run ID recorded in the shipped `MLmodel` (`bdae85f9…`).

---

## 🚧 Archive setup notes

*Reviewed from source.* The folder names in this archive differ from the names the code expects. The terminal captures show an earlier working tree (`…/Workflow-CI/Kriteria 4/Monitoring dan Logging`) with a `namadataset_preprocessing` folder. As shipped, the following references do not resolve:

| Component | Code expects | Archive contains | Minimum adjustment |
| --- | --- | --- | --- |
| `Building Model/modelling*.py` | `namadataset_preprocessing/` | `credit-scoring_preprocessing/` | Rename or copy the folder to `namadataset_preprocessing` |
| `Workflow-CI/MLProject/modelling.py`, `main.yml` (`DATA_DIR`, verify steps) | `MLProject/namadataset_preprocessing/` | `MLProject/credit_scoring_preprocessing/` | Rename the folder and commit it, or CI fails at *Validate prepared dataset* |
| Compose `inference` volume | `./file tambahan/model` | `Additional file/model` | `"./Additional file/model:/app/model:ro"` |
| Compose `prometheus` volume | `./prometheus/prometheus.yml` | `Prometheus/prometheus.yml` | `./Prometheus/prometheus.yml:/etc/prometheus/prometheus.yml:ro` |
| Compose `grafana` volume | `./grafana/provisioning` | `Grafana/provisioning` | `./Grafana/provisioning:/etc/grafana/provisioning:ro` |
| Inference environment | `MLFLOW_MODEL_URI` (no default; no `.env` ships) | Model mounted at `/app/model` | `MLFLOW_MODEL_URI=file:///app/model`, the value shown in the `/health` capture |

The lowercase `prometheus/` and `grafana/` mounts may resolve on case-insensitive file systems (the Windows and macOS defaults) but not on Linux. `./file tambahan/model` does not resolve on any system. `2.prometheus.yml` is identical to `Prometheus/prometheus.yml`; Compose uses the latter.

**Minimal Compose edits** (`Monitoring and Logging/docker-compose.yml`). Change only the keys shown; everything else stays as shipped:

```yaml
services:
  inference:
    volumes:
      - "./Additional file/model:/app/model:ro"
  prometheus:
    volumes:
      - ./Prometheus/prometheus.yml:/etc/prometheus/prometheus.yml:ro
      - prometheus-data:/prometheus
  grafana:
    environment:
      GF_SECURITY_ADMIN_USER: "${GRAFANA_ADMIN_USER}"
      GF_SECURITY_ADMIN_PASSWORD: "${GRAFANA_ADMIN_PASSWORD}"
      GF_USERS_ALLOW_SIGN_UP: "false"
      GF_SMTP_ENABLED: "true"
      GF_SMTP_HOST: "smtp.gmail.com:465"
      GF_SMTP_USER: "${GRAFANA_SMTP_USER}"
      GF_SMTP_PASSWORD: "${GRAFANA_SMTP_PASSWORD}"
      GF_SMTP_FROM_ADDRESS: "${GRAFANA_SMTP_USER}"
      GF_SMTP_FROM_NAME: "Grafana"
      GF_SMTP_SKIP_VERIFY: "false"
    volumes:
      - grafana-data:/var/lib/grafana
      - ./Grafana/provisioning:/etc/grafana/provisioning:ro
```

```dotenv
# Monitoring and Logging/.env  (keep out of version control)
MLFLOW_MODEL_URI=file:///app/model
MODEL_VERSION=local
GRAFANA_ADMIN_USER=<admin-user>
GRAFANA_ADMIN_PASSWORD=<admin-password>
GRAFANA_SMTP_USER=<sender@example.com>
GRAFANA_SMTP_PASSWORD=<smtp-app-password>
```

**Version sets.** The archive pins three Python environments: training (`Building Model/requirements.txt`), CI (`conda.yaml` and `main.yml`), and serving (`Dockerfile`, with the bundle's own `requirements.txt` matching the CI pins). Load the serving bundle with scikit-learn 1.5.2; other versions may warn or fail when unpickling it.

---

## 📎 Provenance and license

- **Dataset:** Hofmann, H. (1994). *Statlog (German Credit Data)*. UCI Machine Learning Repository. <https://archive.ics.uci.edu/dataset/144>
- **Experiment tracking**, as recorded in [`Building Model/DagsHub.txt`](Building%20Model/DagsHub.txt): <https://dagshub.com/hartadewan/mlflow-tracking-ui>
- **Container image**, as recorded in [`Workflow-CI/MLProject/DockerHub.txt`](Workflow-CI/MLProject/DockerHub.txt): <https://hub.docker.com/repository/docker/hartadewan99/credit-scoring-model/>
- **DagsHub client authentication** (`DAGSHUB_USER_TOKEN`): <https://dagshub.com/docs/client/reference/auth>

The DagsHub and Docker Hub links are reproduced from the supplied files; their availability was not checked. **No license file ships in this archive**, so no license is stated here. Check the UCI page for the dataset's terms of use.
