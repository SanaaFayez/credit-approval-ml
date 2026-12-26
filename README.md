# Credit Approval Classification · ML Deployment Portfolio

**Sanaa Fayez Ismail** | Python · scikit-learn · Flask · Docker

An educational, end-to-end classification benchmark that extends my original Model Deployment coursework with a public dataset, reproducible cross-validation, a held-out evaluation, automated tests and a browser-based inference sandbox.

> This is an ML engineering demonstration, not a loan underwriting tool. It does not accept real application details, and benchmark labels are not credit decisions.

## Project Overview

The original loan approval coursework demonstrated how a classifier and preprocessor could be fitted, serialized and connected to a Flask web form. This separate portfolio extension keeps that deployment pattern but uses the anonymized **UCI Credit Approval** dataset. The dataset concerns historical credit-card applications, not mortgage or personal loan applications. Its feature meanings are undisclosed.

The purpose is to show an end-to-end supervised learning and deployment workflow: validation, preprocessing, comparison against a baseline, holdout evaluation, artifact serialization, inference, and software testing.

## Results

| Model | Training-only 5-fold balanced accuracy (mean ± SD) | Mean CV ROC-AUC |
|---|---:|---:|
| Majority-class baseline | 50.0% ± 0.0% | 0.500 |
| Logistic regression | 85.1% ± 2.9% | 0.914 |
| Random forest | **85.5% ± 1.9%** | 0.925 |

**Selected model:** Random forest, based on mean balanced accuracy in cross-validation on the training set alone. The choice was made before evaluating the holdout.

| Held-out metric | Random forest | Majority baseline |
|---|---:|---:|
| Accuracy | 89.9% | 55.8% |
| Balanced accuracy | 89.5% | 50.0% |
| Macro F1 | 0.897 | 0.358 |
| ROC-AUC | 0.967 | 0.500 |
| Positive-class precision | 0.898 | 0.000 |
| Positive-class recall | 0.869 | 0.000 |

Holdout: **138 records**, 77 negative / 61 positive; confusion matrix (rows actual, columns predicted, order negative then positive):

```text
[[71,  6],
 [ 8, 53]]
```

The exact report is in `artifacts/metrics.json`. These are measured benchmark results, not predicted production outcomes.

## Data & Methodology

- 690 anonymized records, 15 features, 2 classes; 383 negative and 307 positive labels.
- 67 missing feature cells; no duplicate feature rows observed.
- Stratified train/holdout split (552 / 138), seed 42.
- Numeric median imputation and standard scaling; categorical mode imputation and one-hot encoding with unseen-category handling.
- Scikit-learn Pipeline ensures each cross-validation fold fits its transformations exclusively to its training partition.
- Fixed hyperparameters for the logistic and forest candidates; no holdout tuning.
- Five-fold stratified cross-validation on the training partition; final model refitted on the full training set.
- One holdout evaluation of the selected model and majority baseline.
- Save the fitted pipeline with Joblib to maintain training–inference consistency.

## Architecture

```text
UCI crx.data → validation → stratified 80:20 split
                                   │
                    training-only 5-fold CV
                                   │
              baseline / logistic / random forest
                                   │
               select using balanced accuracy
                                   │
          refit on training set → holdout evaluation
                                   │
                 Joblib pipeline + metrics JSON
                                   │
      Flask dashboard → POST /predict → pipeline → anonymous label
```

The dashboard presents training-only comparisons, holdout metrics, the confusion matrix and three manually authored fictional input combinations. The application accepts only those predefined examples and does not collect any personal or financial details.

## Run on Windows

Requires Python 3.12. Extract the ZIP and open PowerShell in the project folder.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe train_model.py
.\.venv\Scripts\python.exe app.py
```

Open http://127.0.0.1:8000 in your browser.

On Linux/macOS, use `python3 -m venv .venv` followed by `.venv/bin/python` for all subsequent commands. Training generates the local model artifact; only load artifacts built locally from trusted code.

## Test

After running training, use:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

**Verified:** eight tests passed, covering dataset integrity, metrics, preprocessing with missing and unseen categories, fictional demonstration examples, dashboard rendering, prediction, CSS and invalid input handling. The running Flask server was also tested with live HTTP GET and POST requests.

## Container configuration

```bash
docker build -t credit-approval-benchmark .
docker run --rm -p 127.0.0.1:8000:8000 credit-approval-benchmark
```

Dockerfile uses Python 3.12, installs dependencies, trains inside the image and serves via Gunicorn. Container build was not tested because Docker was unavailable.

## Repository Layout

```text
data/crx.data          # Licensed UCI benchmark, original bytes
data/README.md         # Citation, source, license and checksum
train_model.py         # Data preparation, CV, model selection and metrics
app.py                 # Local dashboard and fictional example inference
templates/index.html   # Dashboard and form
static/style.css       # Responsive visual design
artifacts/metrics.json # Benchmark results from verified run
tests/test_portfolio.py
requirements.txt
Dockerfile
```

## Limitations & Responsible Use

- The source is a small historical credit-card application dataset with anonymized attributes. Their underlying meanings and original decision process are not known.
- Anonymization does not demonstrate that protected characteristics or proxies are absent. Fairness cannot be established from this dataset.
- Observed historical labels are not necessarily fair or correct, and class prediction is not evidence of borrower creditworthiness.
- Single fixed holdout and training-only cross-validation are useful for comparative demonstration but cannot establish performance on modern or external populations; further external and temporal validation would be needed.
- No real applicant data should be entered, and no approvals or denials should be based on this project. The local web interface only allows fictional example IDs.

## Data Source

Quinlan, J. (1987). *Credit Approval* [Dataset]. UCI Machine Learning Repository. [DOI: 10.24432/C5FS30](https://doi.org/10.24432/C5FS30). [Dataset documentation](https://archive.ics.uci.edu/dataset/27/credit+approval). CC BY 4.0; original dataset file included with attribution in `data/README.md`.

## Project Context

Based on the original Model Deployment coursework by Sanaa Fayez Ismail under Dr. Omar Mokhtar. This portfolio extension was prepared with AI assistance, with new public-data experiments, tests, interface and documentation. It is a separate educational benchmark, not an assertion that the original loan dataset achieved these results or that the system was commercially deployed.
