# Used Car Price Prediction Using Random Forest Regressor

A supervised machine learning regression project that estimates a used car's selling price from its vehicle specifications and listing characteristics. It uses a **Random Forest Regressor** with a reproducible preprocessing pipeline, grouped cross-validation, graphical analysis, and evaluation on a held-out test set.

## Problem Statement

The prices of used cars depend on many factors, including brand, model, age, distance driven, fuel type, transmission, mileage, engine capacity, power, and seating capacity. This project aims to learn the relationship between these features and selling price and predict the price of a used vehicle from historical CarDekho data.

**Target variable:** `selling_price` (continuous numerical value).

## Project Objectives

- Clean and analyze the supplied dataset.
- Identify relationships between vehicle attributes and selling price.
- Build a leakage-aware Random Forest regression pipeline.
- Tune model hyperparameters with grouped cross-validation.
- Evaluate against a simple median-price baseline using multiple regression metrics.
- Interpret the model and demonstrate a prediction for a new vehicle.

## Dataset

The project uses `cardekho_imputated.csv`, a dataset containing used-car listing information.

| Dataset characteristic | Value |
|---|---:|
| Original records | 15,411 |
| Original columns | 14 |
| Duplicate listings removed | 167 |
| Invalid seat values handled | 2 |
| Cleaned records | 15,244 |
| Predictor features | 11 |
| Unique cleaned brands | 31 |
| Training records | 12,209 |
| Held-out test records | 3,035 |

### Input Features

| Feature | Description |
|---|---|
| `brand`, `model` | Vehicle manufacturer and model |
| `vehicle_age` | Vehicle age in years |
| `km_driven` | Distance driven |
| `seller_type` | Type of seller |
| `fuel_type` | Fuel or propulsion type |
| `transmission_type` | Manual or automatic |
| `mileage` | Recorded mileage or efficiency |
| `engine` | Recorded engine capacity |
| `max_power` | Recorded maximum power |
| `seats` | Seating capacity |

The exported row index and redundant car name are excluded. Prices are reported in the original dataset units; a lakh is 100,000 units. The exact currency and some measurement units are not explicitly documented in the supplied CSV, so confirm them before financial use.

## Technologies Used

- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- Jupyter Notebook / Google Colab
- Joblib (optional model export)

## Project Workflow

```mermaid
flowchart TD
    A[CarDekho Dataset] --> B[Cleaning and Validation]
    B --> C[Grouped Train-Test Split]
    C --> D[Training-Set EDA]
    D --> E[Preprocessing Pipeline]
    E --> F[Random Forest Regressor]
    F --> G[Grouped Cross-Validation and Tuning]
    G --> H[Held-Out Regression Evaluation]
    H --> I[Feature Interpretation and Prediction]
```

## Methodology

### 1. Data Cleaning

- Remove the exported index and redundant car name.
- Normalize inconsistent brand capitalization and strip category whitespace.
- Remove duplicate listings while retaining identical predictor profiles that have different prices.
- Convert the two zero-seat entries to missing values and impute them inside the training pipeline.
- Retain extreme prices and distance values for transparent evaluation.

### 2. Exploratory Data Analysis

The notebook visualizes the selling-price distribution, frequent brands and models, fuel and seller categories, transmission, age and price, numerical feature distributions, category-based box plots, scatter plots and correlation heatmaps. The relationship plots use only the training partition.

### 3. Feature Engineering and Grouped Split

A GroupShuffleSplit assigns approximately 80% of unique predictor groups to training and 20% to testing. The actual test row fraction is 19.91%. Identical predictor profiles cannot occur in both partitions, including during grouped cross-validation.

The preprocessing pipeline uses median imputation for numeric features, most-frequent imputation for categorical features and one-hot encoding. Tree-based Random Forest models do not require feature scaling. Unknown categories are handled by the encoder, with reliability cautions in the prediction function.

### 4. Random Forest Regression

Random Forest combines a collection of decision trees. Trees learn from bootstrap samples and a random subset of candidate features at each split; the regression prediction is the average of the individual tree predictions.

```text
Predicted price = (prediction_1 + prediction_2 + ... + prediction_T) / T
```

Here, T is the number of decision trees. The model can learn nonlinear relationships without assuming a linear price function.

### 5. Hyperparameter Tuning

GridSearchCV evaluates four configurations using three-fold GroupKFold cross-validation. The goal is to minimize validation MAE in original price units.

| Parameter | Search or setting | Selected value |
|---|---|---|
| Number of trees | Fixed | 80 |
| Maximum features | Fixed | 0.6 |
| Maximum depth | 18, None | 18 |
| Minimum samples per leaf | 1, 3 | 1 |

Best grouped training CV MAE: **102,307** source units.

The tuned pipeline is refitted on the complete training set. The test set is not used to select hyperparameters.

## Model Evaluation and Results

### Held-Out Test Performance

| Metric | Median Baseline | Reference Random Forest | Tuned Random Forest |
|---|---:|---:|---:|
| MAE | 393,081 | 100,123 | 97,905 |
| RMSE | 840,121 | 323,808 | 302,248 |
| Median absolute error | 205,000 | 53,881 | 53,897 |
| R-squared | -0.0690 | 0.8412 | 0.8616 |
| MAPE (%) | 54.26% | 13.52% | 13.23% |

- **MAE:** Mean absolute prediction error.
- **RMSE:** Root mean squared error, which penalizes large errors more strongly.
- **Median absolute error:** Median magnitude of prediction errors.
- **R-squared:** Regression measure of explained variance relative to a constant mean predictor. It is not classification accuracy.
- **MAPE:** Mean absolute percentage error, which can overweight lower-priced vehicles.

The tuned model reduces test MAE by **75.09%** relative to the median-price baseline. Compared with the reference forest, tuning reduced test MAE by 2.22%. The tuned model's training R-squared is 0.9822 and its test R-squared is 0.8616; any gap is a reminder that training performance is not a substitute for evaluation on unseen data.

### Error by Actual Price Band

| Actual price band (lakh units) | Test listings | MAE (source units) | MAPE |
|---|---:|---:|---:|
| Up to 3 | 446 | 42,951 | 20.95% |
| 3–6 | 1,248 | 57,405 | 12.85% |
| 6–10 | 860 | 79,934 | 10.40% |
| 10–20 | 329 | 151,585 | 11.00% |
| 20+ | 152 | 577,163 | 14.50% |

The breakdown helps show how performance changes at different price levels. Rare luxury vehicles may have disproportionately large prediction errors.

## Visualizations

The executed notebook includes **18 graphical outputs**, with a consistent navy, blue, teal, coral, gold and purple palette.

- Duplicate removal and missing feature visualization.
- Linear and log-scale selling-price distributions.
- Brand and model frequency charts.
- Fuel, seller and transmission counts.
- Median price by brand and by age group.
- Category-wise selling-price box plots.
- Price versus age and distance scatter plots.
- Numerical feature distributions and correlation heatmap.
- Grouped cross-validation tuning heatmap.
- Model and training-versus-test comparisons.
- Actual-versus-predicted scatter plots.
- Residual plots and residual distributions.
- Error comparison by price band.
- Aggregated Random Forest and permutation feature importance charts.

## Model Interpretation

Encoded-feature importance is aggregated back to the original eleven predictor columns. Permutation importance estimates how much test-sample MAE changes after shuffling each original feature. These diagnostics can identify useful predictive signals, but importance is not proof that a feature causes a particular price.

## Repository Structure

```text
Used-Car-Price-Prediction/
├── README.md
├── Used_Car_Price_Prediction_Random_Forest.ipynb
└── cardekho_imputated.csv
```

### Supplied Legacy Artifacts (Optional)

The following artifacts were supplied alongside the dataset:

- `car_price_model.pkl`
- `brand_mapping.pkl`
- `model_mapping.pkl`
- `training_columns.pkl`
- `scaler.pkl`

They are not required for the new implementation. The notebook inventories available artifacts and inspects the small serialized feature-name list without deserializing the model or mappings. It trains a fresh pipeline because the earlier training split and preprocessing cannot be verified. The legacy estimator is large and should not be uploaded unnecessarily.

## Installation and Usage

1. Install Python 3 with scikit-learn 1.2 or later and the required libraries:

```bash
pip install pandas numpy matplotlib seaborn "scikit-learn>=1.2" ipython notebook joblib
```

2. Download or clone the repository and keep the CSV and notebook together. Start Jupyter Notebook:

```bash
jupyter notebook
```

3. Open [Used_Car_Price_Prediction_Random_Forest.ipynb](Used_Car_Price_Prediction_Random_Forest.ipynb) and select **Run All**. The notebook contains saved outputs and graphs, but rerunning the cells trains the model from the dataset. For Colab, upload the CSV first.

### Predict a New Car Price

Edit the hypothetical `new_car` dictionary in the notebook and call:

```python
predict_car_price(new_car)
```

The included example is a five-year-old Maruti Alto with 45,000 km driven, a petrol engine and manual transmission. The fitted model estimates:

**286,538.68 source units (2.865 lakh)**

This is an educational model estimate, not a current price quote. Predictions may be unreliable for rare or unseen vehicle configurations.

### Optional Model Export

Set `EXPORT_MODEL = True` in the notebook to generate a new `trained_car_price_rf_pipeline.joblib` containing the fitted preprocessing and estimator. It is not needed to run the notebook and does not replace any existing supplied model artifact. Only load trusted serialized models with compatible library versions.

## Limitations

- The dataset is historical and already imputed; upstream preprocessing and collection dates are not verified.
- Vehicle condition, location, ownership, variants, negotiations and other market factors are missing.
- Identical predictor groups are separated, but near-duplicates or the same physical car with different recorded features may appear across partitions.
- The model may struggle with rare brands, expensive vehicles and unseen combinations.
- Random Forest generally cannot extrapolate beyond its learned target range.
- The bounded hyperparameter search does not guarantee stronger performance on every test metric.
- The dataset currency is not independently verified and the model is not a real-time market appraisal.

## Future Improvements

- Collect recent, verified listings with condition, variant, location, ownership and listing dates.
- Validate performance on future time periods and independent datasets.
- Compare log-target Random Forest and gradient boosting on identical splits.
- Explore prediction intervals, richer features and subgroup error analysis.
- Build an interface for validated price estimates.

## Conclusion

The project demonstrates an end-to-end supervised regression workflow using Random Forest. The tuned model achieves a held-out MAE of **97,905**, RMSE of **302,248**, and R-squared of **0.8616** on the supplied dataset. The notebook includes results from a median-price baseline and reference forest, along with visual diagnostics and limitations.

## Data Attribution

The CarDekho CSV and optional legacy artifacts were supplied for this project. Their original source, licence and redistribution permission have not been independently verified. Add the appropriate dataset attribution and confirm permission before publishing them publicly.
