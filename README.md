# Credit Risk Assessment and Model Optimization Using TPOT and Feature Engineering

## Overview
An end-to-end pipeline for **credit risk assessment** on the **Home Credit Default Risk** dataset, covering exploratory data analysis, multi-table feature engineering, and automated model selection with TPOT. The goal is to predict whether a client will default on a loan.

The dataset is heavily imbalanced: **8.07%** of the 307,511 applicants in `application_train.csv` defaulted. That imbalance drives most of the modeling decisions below, and it is the reason accuracy is a poor headline metric for this problem (see [Results](#results)).

The project covers:
- **EDA** across all seven source tables.
- **Multi-table feature engineering**, joining six auxiliary tables onto the main application table (474 columns before preprocessing).
- **Automated model selection and hyperparameter tuning** using TPOT's genetic search.
- Evaluation via **ROC-AUC**, **precision/recall**, and a **confusion matrix**.

---

## Key Features

1. **Exploratory Data Analysis**
   - Target imbalance quantified (8.07% positive rate).
   - Distribution and relationship plots for variables such as `AMT_GOODS_PRICE`, `DAYS_BIRTH`, and `NAME_HOUSING_TYPE`.
   - Per-table `describe()` summaries for bureau, previous applications, credit card balance, POS cash, and installments.

2. **Feature Engineering**
   - Two-level aggregation on the bureau tables: `bureau_balance` is aggregated to `SK_ID_BUREAU`, merged into `bureau`, then aggregated again to `SK_ID_CURR`.
   - Numeric aggregations (`min`, `max`, `mean`, `median`, `sum`, `count`) computed per client across Bureau, Previous Applications, Credit Card Balance, POS Cash, and Installments Payments.
   - Categorical columns one-hot encoded and averaged per client, then filtered by prevalence.
   - Derived features: `EXT_SOURCE_COMB1/2/3` (pairwise products), `EXT_SOURCE_1/2/3_SQR`, `CREDIT_OVER_INCOME`, `AGE_OVER_CHILDREN`, `CREDIT_LENGTH`, and `STABILITY`.

3. **Automated Machine Learning**
   - TPOT genetic search (`generations=250`, `population_size=12`, `scoring='f1'`), evaluating 3,012 candidate pipelines using TPOT's default 5-fold cross-validation.
   - Selected pipeline:
     ```
     GaussianNB(SelectPercentile(LinearSVC(RandomForestClassifier(
         bootstrap=True, criterion=entropy, max_features=0.05,
         min_samples_leaf=20, min_samples_split=14, n_estimators=100),
         C=0.01, dual=False, loss=squared_hinge, penalty=l2, tol=0.1),
         percentile=1))
     ```

4. **Model Evaluation**
   - Held-out test set (25%, random split).
   - Metrics reported at the default 0.5 probability threshold, plus a threshold-independent ROC-AUC.

---

## Project Steps

1. **Data Preprocessing**
   - Columns with excessive missingness dropped from the application and previous-application tables.
   - Rows with above-average missingness dropped (see [Known Limitations](#known-limitations)).
   - Numeric missing values imputed with `IterativeImputer` (LinearRegression estimator, `add_indicator=True`).
   - Numeric features scaled with `RobustScaler`.
   - Categorical features encoded with Weight of Evidence (`category_encoders.WOEEncoder`), then median-imputed.
   - All transformers are fit on the training split only and applied to the test split via `transform`.

2. **Feature Aggregation**
   - Auxiliary tables grouped to one row per `SK_ID_CURR` and left-joined onto the application table.

3. **Model Training and Evaluation**
   - TPOT searches over model families and hyperparameters; the best pipeline is refit on the full training split.
   - Predictions, confusion matrix, and ROC curve computed on the held-out test set.

---

## Results

Measured on the held-out test split at a 0.5 decision threshold:

| Metric | Value | Notes |
| --- | --- | --- |
| **ROC-AUC** | **74.64%** | Primary metric — threshold-independent |
| Precision | 26.44% | At threshold 0.5 |
| Recall | 39.73% | At threshold 0.5 |
| F<sub>β</sub> (β ≈ 0.91) | 31.17% | See note below |
| Accuracy | 85.00% | **Below the majority-class baseline — see note** |

**On accuracy:** the test split is roughly 91% non-default, so a model that predicts "no default" for every applicant scores about **91.2%** accuracy. The 85.00% figure here is *worse* than that trivial baseline and should not be read as a measure of model quality. Accuracy is listed only for completeness; ROC-AUC is the metric that reflects ranking performance on an imbalanced target.

**On the F-score:** the notebook computes an F<sub>β</sub> score with `β = 1 - prevalence ≈ 0.91`, not a standard F1. Because β < 1, it weights precision above recall. The true F1 for these precision/recall values is 31.75%. For credit risk the weighting arguably belongs the other way around (a missed defaulter typically costs more than a rejected good applicant), which would call for β > 1.

**Context for the AUC:** logistic regression on the three raw `EXT_SOURCE` columns alone scores roughly 0.74–0.75 AUC on this dataset, and a standard gradient-boosting baseline on aggregated features reaches roughly 0.78–0.79. The 0.7464 achieved here therefore reflects little lift from the feature engineering — the search converged on Gaussian Naive Bayes over `percentile=1` of the features — roughly a dozen columns out of the ~900+ that reach the model after imputation indicators are added — discarding almost all of the engineered inputs.

Plots produced in the notebook: confusion matrix heatmap and ROC curve.

---

## Known Limitations

Documented honestly, since they materially affect the numbers above:

- **Row filtering shifts the population.** Rows with above-average missingness are dropped *before* the train/test split. These are largely thin-file applicants with no bureau or previous-application history. This raises the test-set default rate from 8.07% to roughly 8.8%, and in production these applicants still have to be scored.
- **`DAYS_EMPLOYED` sentinel not handled.** The value `365243` (Home Credit's code for "not employed") is present in ~18% of rows and is passed through the day-to-year conversion unchanged, producing a minimum `YEARS_EMPLOYED` of −1025.96. This also corrupts the derived `STABILITY` feature.
- **Day-to-year conversion divides by 356 instead of 365**, inflating all age and tenure values by about 2.5%.
- **The `RepeatedKFold` object is never used.** It is constructed but not passed to `TPOTClassifier`, so TPOT's default 5-fold CV is what actually ran.
- **Optimizing for F1 is a questionable objective** for a problem where the deliverable is a ranked probability of default and the cutoff is a downstream policy decision. ROC-AUC or a cost-weighted metric would suit better.
- **TPOT search budget is poorly allocated.** A population of 12 gives the genetic algorithm little diversity; the logged best score sits unchanged at 0.31334 for 123 consecutive generations before moving once to 0.31393.
- **Feature names are lost** at the `IterativeImputer` step, so the final model offers no feature-importance interpretability — a real constraint for credit models, which typically require reason codes.
- **No stratification or random seed** in `train_test_split`, so results are not exactly reproducible.
- **WoE encoding is fit on the full training target** without out-of-fold encoding, which risks overfitting on high-cardinality columns such as `ORGANIZATION_TYPE` (58 levels).
- **The time dimension is discarded.** `MONTHS_BALANCE` is dropped from the credit card and POS cash aggregations, so a delinquency from four years ago is weighted the same as one from last month.
- **The exported TPOT pipeline is not committed** — `tpot_clf.export('tpot')` writes a file that is not tracked in this repository.

---

## Possible Improvements

- Keep thin-file applicants and represent missingness with indicator features instead of dropping rows.
- Switch the search objective to `roc_auc`; treat the decision threshold as a separate, explicit choice driven by a cost matrix.
- Handle the `365243` sentinel as NaN plus an anomaly flag, and fix the 356 → 365 divisor.
- Replace `IterativeImputer` with median imputation plus indicators — far cheaper at this column count and no worse for tree-based models.
- Restructure preprocessing as a `Pipeline` + `ColumnTransformer` to preserve feature names and make leakage structurally difficult.
- Compare against a LightGBM baseline with native categorical and NaN handling, tuned with Optuna.
- Add recency-weighted features (last 3/6/12-month delinquency rates and trends) rather than aggregating over full history.
- Add credit-domain reporting: Gini, KS statistic, score-band tables, and calibration curves.

---

## Repository Contents

| File | Description |
| --- | --- |
| `Credit Risk Assessment.ipynb` | Full analysis notebook with EDA, feature engineering, modeling, and stored outputs |
| `Credit Risk Assessment.html` | Rendered notebook, viewable without Jupyter |
| `tpot_pipeline.py` | The notebook's workflow as a standalone script |
| `README.md` | This file |

---

## How to Run

### Prerequisites
- Python 3.9 (developed on 3.9.12)
- Install dependencies:
  ```bash
  pip install pandas numpy matplotlib seaborn scikit-learn tpot category_encoders
  ```

### Steps

1. **Clone this repository:**
   ```bash
   git clone https://github.com/dturnover/Credit-Risk-Assessment-with-TPOT.git
   cd Credit-Risk-Assessment-with-TPOT
   ```

2. **Download the data.** The CSVs are not included in this repository (they total roughly 2.5 GB). Download them from the
   [Home Credit Default Risk competition](https://www.kaggle.com/competitions/home-credit-default-risk/data) on Kaggle
   and place them in the repository root:

   ```
   application_train.csv
   bureau.csv
   bureau_balance.csv
   credit_card_balance.csv
   installments_payments.csv
   POS_CASH_balance.csv
   Previous_Application.csv
   ```

   > **Note:** Kaggle ships this file as `previous_application.csv` (lowercase). The code expects
   > `Previous_Application.csv`, so rename it after downloading:
   > ```bash
   > mv previous_application.csv Previous_Application.csv
   > ```

3. **Run the analysis** — either open the notebook:
   ```bash
   jupyter notebook "Credit Risk Assessment.ipynb"
   ```
   or run the script directly:
   ```bash
   python tpot_pipeline.py
   ```

### Runtime and memory notes
- Expect **16 GB+ of RAM**. The joined feature matrix is roughly 300,000 rows by several hundred columns (which close to doubles once imputation indicators are added), and `IterativeImputer` holds several copies in memory.
- The TPOT search evaluates 3,012 pipelines and takes **many hours** on a typical machine. To sanity-check the pipeline first, lower `generations` in `tpot_pipeline.py:213`.
- The script writes the exported pipeline to a file named `tpot` in the working directory.
