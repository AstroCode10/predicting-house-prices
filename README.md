# House Prices – Advanced Regression with Feature Engineering & SHAP Interpretability

This repository contains an end-to-end machine learning pipeline developed for the **Kaggle House Prices: Advanced Regression Techniques** competition. The project focuses on building a strong, interpretable regression model using extensive feature engineering, custom preprocessing transformers, and SHAP-based model explanations.

## Project Overview

The goal of this project is to accurately predict residential sale prices using a combination of numeric, categorical, and interaction-based features. The solution emphasizes **data leakage prevention**, **robust preprocessing**, and **model interpretability**, rather than relying on black-box performance alone.

The final model is an `ExtraTreesRegressor` trained on log-transformed target values, evaluated using **nested cross-validation**, and interpreted using **SHAP (SHapley Additive exPlanations)**.

## Key Components

### 1. Data Preparation
- Removes identifiers and transaction-specific features that could cause leakage.
- Splits features into numeric and categorical subsets.
- Applies `log1p` transformation to the target (`SalePrice`) to stabilize variance.

### 2. Custom Transformers
- **OutlierRemover**: Clips numeric features using configurable percentile bounds.
- **InteractionAdder**: Creates domain-informed interaction features (e.g., size × quality, bathroom density, garage usefulness).
- **FrequencyEncoder**: Encodes high-cardinality categorical variables using normalized frequency.
- **TargetEncoder** (implemented but not used in the final pipeline): Supports smoothed mean encoding.

All transformers are fully compatible with scikit-learn pipelines.

### 3. Feature Engineering
The model heavily relies on engineered interaction features such as:
- Living area × overall quality
- Basement utilization ratios
- Bathrooms per bedroom
- Garage area × capacity
- Outdoor space aggregation

These features capture non-linear relationships that strongly influence house prices.

### 4. Modeling Pipeline
- Uses `ColumnTransformer` to process numeric and categorical data separately.
- Numeric pipeline: median imputation → outlier clipping → interaction generation.
- Categorical pipeline:
  - Ordinal encoding for quality-related features
  - One-hot encoding for low-cardinality variables
  - Frequency encoding for high-cardinality variables
- Final estimator: `ExtraTreesRegressor` with tuned depth and leaf size.

### 5. Evaluation Strategy
- Nested cross-validation with inner grid search and outer performance estimation.
- Metric: Root Mean Squared Error (RMSE) on log-transformed prices.

### 6. Model Interpretability (SHAP)
- Global feature importance using SHAP summary bar plots.
- Dependence plots showing interaction effects (e.g., `GrLivArea × OverallQual`).
- Local explanations via SHAP force plots for individual predictions.

SHAP analysis confirms that **house size and quality interactions dominate predictions**, providing both accuracy and transparency.

## Output
- Generates a Kaggle-ready `submission.csv`
- Saves SHAP plots and interactive HTML explanations for reporting

## Conclusion

This project demonstrates how careful preprocessing, domain-driven feature engineering, and explainable ML techniques can produce a high-performing and interpretable regression model for real-world tabular data.
