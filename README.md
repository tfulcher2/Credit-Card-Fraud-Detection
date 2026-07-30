# Credit Card Fraud Detection Using Machine Learning

## Project overview

This project trains and compares several machine-learning models for detecting
fraudulent credit-card transactions. The goal is to identify fraudulent
activity while limiting false positives in a highly imbalanced dataset.

The models included are:

- Logistic Regression
- Support Vector Machine with an RBF kernel
- Gradient Boosting
- Random Forest

The project also uses SHAP to explain the relative influence of each feature on
model predictions.

## Dataset

The project uses the Kaggle Credit Card Fraud Detection dataset. It contains:

- 284,807 transactions and 31 columns
- `Class = 0` for legitimate transactions
- `Class = 1` for fraudulent transactions
- Approximately 0.17% fraudulent transactions
- PCA-transformed features `V1` through `V28`
- `Time`, representing seconds elapsed since the first transaction
- `Amount`, containing the transaction amount

### Downloading and using the dataset

1. Open the [Credit Card Fraud dataset on Kaggle](https://www.kaggle.com/datasets/joebeachcapital/credit-card-fraud).
2. Sign in to Kaggle or create a free Kaggle account if prompted.
3. Select **Download** on the dataset page.
4. Extract the downloaded ZIP archive.
5. Copy `creditcard.csv` into this project's top-level directory, alongside
   `combined_credit_card_fraud.py`.
6. Install the project requirements and run:

   ```bash
   python combined_credit_card_fraud.py
   ```

The script uses `creditcard.csv` from the current directory by default. If you
keep the CSV elsewhere, provide its location with `--csv`:

```bash
python combined_credit_card_fraud.py --csv /path/to/creditcard.csv
```

The CSV must retain its original headers, including `Time`, `Amount`, `Class`,
and PCA features `V1` through `V28`. The dataset is not stored in this
repository because of its size and the dataset publisher's terms.

## Requirements

- Python 3.12 or another version compatible with the packages in
  `requirements.txt`
- pandas
- scikit-learn
- SHAP
- Matplotlib

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

On Windows, activate it with:

```powershell
.venv\Scripts\activate
```

Install the dependencies:

```bash
python -m pip install -r requirements.txt
```

## Running the project

To train and evaluate every model with SHAP explanations:

```bash
python combined_credit_card_fraud.py
```

To run only selected models:

```bash
python combined_credit_card_fraud.py --models logistic random_forest
```

To use a dataset at another location:

```bash
python combined_credit_card_fraud.py --csv /path/to/creditcard.csv
```

To skip SHAP calculations:

```bash
python combined_credit_card_fraud.py --no-shap
```

The script displays one metric bar chart for each trained model and a grouped
chart comparing accuracy, precision, recall, and F1-score. To run without
opening chart windows, use:

```bash
python combined_credit_card_fraud.py --no-plots
```

SHAP calculations use bounded samples to keep explanation time manageable. You
can change those limits:

```bash
python combined_credit_card_fraud.py \
  --shap-samples 100 \
  --shap-background 50
```

All evaluation metrics and SHAP feature rankings are printed in the terminal.
Charts are displayed interactively, and the script does not write result files.

## Data preprocessing

The script:

1. Loads the CSV and verifies the required `Class` column.
2. Removes duplicate rows.
3. Validates the binary target and checks for missing values.
4. Creates a stratified 80/20 train-test split.
5. Standardizes only `Time` and `Amount` using statistics learned from the
   training set.
6. Keeps all PCA features (`V1` through `V28`) without additional feature
   selection.

## Models

### Logistic Regression

Logistic Regression provides an efficient and interpretable baseline. Balanced
class weights help account for the severe class imbalance.

### RBF Support Vector Machine

The Support Vector Machine uses a radial basis function kernel to model
nonlinear decision boundaries. It is typically the slowest model in the
project, particularly on the full dataset.

### Gradient Boosting

Gradient Boosting combines weak decision trees sequentially to learn complex
patterns in the transaction data.

### Random Forest

Random Forest combines many decision trees and averages their predictions. In
the team's experiments, it produced the strongest balance between precision,
recall, and F1-score.

## Evaluation metrics

Accuracy alone can be misleading because legitimate transactions greatly
outnumber fraudulent transactions. The script reports:

- Confusion matrix
- Precision
- Recall
- F1-score
- ROC-AUC
- Average precision (PR-AUC summary)

Precision measures how many transactions flagged as fraud were actually
fraudulent. Recall measures how many fraudulent transactions the model found.
Average precision is especially useful for evaluating this imbalanced dataset.

## SHAP explainability

SHAP estimates how strongly each feature contributes to a model's predictions.
The script uses model-specific explainers for linear and tree models and a
bounded permutation explainer for the RBF SVM. For each trained model, it prints
a table ranking features by mean absolute SHAP value.

Because `V1` through `V28` are anonymized PCA components, SHAP can identify
which components matter most but cannot provide their original business
meaning.

## Example Random Forest results

The team's earlier Random Forest experiment produced:

| Metric | Result |
| --- | ---: |
| Accuracy | 99.95% |
| Precision | 90.59% |
| Recall | 78.57% |
| F1-score | 84.15% |

Confusion matrix:

```text
[[56856     8]
 [   21    77]]
```

These results are included as a historical project result. Exact metrics can
vary with code, dependency, preprocessing, and dataset changes.

## Limitations

- Fraud represents only a very small percentage of the dataset.
- The anonymized PCA components limit direct business interpretation.
- The dataset contains transactions collected over approximately two days.
- Performance on newer or real-time banking data may differ.
- Model thresholds and hyperparameters have not been optimized for a specific
  bank's costs or operating requirements.

## Possible improvements

- Tune hyperparameters with cross-validation.
- Evaluate precision-recall curves and operating thresholds.
- Compare cost-sensitive learning and carefully validated resampling methods.
- Test XGBoost, LightGBM, or neural-network approaches.
- Train on larger and more recent transaction datasets.
- Monitor data drift and production model performance.
- Deploy the selected model behind a real-time fraud detection API.

## Team members

- Bryce Zinnerman
- Joshua Agoda
- Thomas Fulcher

The team collaborated on preprocessing, model development, evaluation,
explainability, analysis, and presentation materials.

## License

This project was created for academic purposes. The original dataset remains
subject to the terms provided by Kaggle and the dataset publisher.
