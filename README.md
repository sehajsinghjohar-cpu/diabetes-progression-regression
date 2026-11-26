# Predicting Diabetes Progression with Linear, Ridge & Lasso Regression

A regression project that predicts how far a patient's diabetes will progress over one year, using baseline health measurements. It compares simple, multiple, and regularised (Ridge and Lasso) linear regression, and checks the results with a held-out test set, 5-fold cross-validation and residual diagnostics.

## Problem

Doctors can plan follow-up care better if they know which patients are likely to get worse fastest. This project asks: **using 10 routine measurements taken at a baseline visit, how well can we predict a patient's disease progression one year later, and which measurements matter most?**

## Dataset

The [scikit-learn Diabetes dataset](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset) (`sklearn.datasets.load_diabetes`)

- **442 patients**, **10 features**, no missing values
- **Target:** a quantitative measure of disease progression one year after baseline (range ≈ 25–346)
- Features come pre-scaled (mean-centred), so coefficients can be compared with each other in size

| Feature | Meaning |
|---|---|
| age | Age |
| sex | Sex |
| bmi | Body mass index |
| bp | Average blood pressure |
| s1 | Total serum cholesterol |
| s2 | LDL ("bad") cholesterol |
| s3 | HDL ("good") cholesterol |
| s4 | Total cholesterol / HDL ratio |
| s5 | Log of serum triglycerides |
| s6 | Blood sugar level |

## Approach

1. **Exploratory analysis:** distributions, a correlation heatmap, and scatter plots of key features against the target
2. **Simple linear regression:** BMI only, as a baseline
3. **Multiple linear regression (OLS):** all 10 features
4. **Train/test split:** 80/20 with `random_state=42` for reproducibility; every model is fitted on the training set only and scored on the same unseen test set
5. **Regularisation:** Ridge (`RidgeCV`) and Lasso (`LassoCV`), with the penalty strength (alpha) chosen by cross-validation over 50 values from 10⁻⁴ to 10²
6. **Robustness check:** 5-fold cross-validation on the full dataset, to check that the test-set ranking isn't luck from one split
7. **Residual diagnostics:** residual plot for the final Lasso model on the test set

## Results

### Held-out test set (89 patients)

| Model | MAE | R² |
|---|---|---|
| Simple (BMI only) | 52.26 | 0.233 |
| Multiple Linear (OLS) | 42.79 | 0.453 |
| Ridge (α = 0.0029) | 42.82 | 0.454 |
| **Lasso (α = 0.0869)** | **42.82** | **0.472** |

### 5-fold cross-validation (R², mean ± std)

| Model | Mean R² | Std |
|---|---|---|
| Simple (BMI only) | 0.324 | 0.067 |
| Multiple Linear (OLS) | 0.482 | 0.049 |
| Ridge | 0.482 | 0.049 |
| Lasso | 0.481 | 0.048 |

### Lasso coefficients (fitted on the training set)

| Feature | Coefficient |
|---|---|
| bmi | +553.6 |
| s5 (triglycerides) | +455.5 |
| bp | +308.3 |
| s6 (blood sugar) | +34.0 |
| s1 (total cholesterol) | −93.7 |
| sex | −162.0 |
| s3 (HDL) | −232.8 |
| age, s2, s4 | 0 (dropped) |

## Key Findings

- **Using all 10 features clearly beats BMI alone.** Mean cross-validated R² rises from 0.32 to 0.48, and test MAE falls by about 9.5 points.
- **OLS, Ridge and Lasso predict equally well.** Cross-validated R² is about 0.48 for all three. Lasso's slightly higher test-set score (0.472) was partly luck from that one split.
- **Lasso is the recommended model.** It matches the full model's accuracy with only **7 of 10 features**, which makes it simpler, easier to explain and cheaper to use in practice (fewer blood tests).
- **Strongest predictors of faster progression:** BMI, serum triglycerides (s5) and blood pressure. These were large and positive in every model.
- **The cholesterol features overlap.** s1, s2, s3 and s4 all measure cholesterol, and s4 is calculated from s1 and s3. In plain OLS this produced large opposing coefficients for s1 and s2. Lasso removed s2 and s4 and kept HDL (s3) as the main cholesterol signal: **higher "good" cholesterol is associated with slower progression.**
- **Age adds little** once BMI, blood pressure and blood markers are known. Its coefficient changed sign between models and Lasso dropped it.
- **Residuals** on the test set are spread evenly around zero with no curve or funnel shape, which supports the linearity and constant-variance assumptions.

## Limitations

- An R² of about 0.48 means roughly half the variation in progression is **not explained** by these 10 measurements. Diet, medication, physical activity and genetics are not in the dataset.
- The dataset is small (442 patients), so single-split scores vary noticeably; cross-validation results are the more reliable guide.
- The target is a dataset-specific progression score, not a clinical diagnosis. This model estimates *how much* the disease progresses; it does not *detect* diabetes.

## How to Run

```bash
git clone <your-repo-url>
cd <your-repo-folder>
pip install -r requirements.txt
jupyter notebook diabetes_regression.ipynb
```

The dataset loads directly from scikit-learn, so no download is needed.

## Tech Stack

Python · pandas · NumPy · scikit-learn · Matplotlib · seaborn

## Next Steps

- Try polynomial features or tree-based models (Random Forest, Gradient Boosting) to capture non-linear effects
- Extend to disease **detection** with logistic regression on a classification dataset (e.g. Breast Cancer Wisconsin)
