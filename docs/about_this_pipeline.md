The goal is to make sure every `.py` file has one clear responsibility, and that the notebooks and Python modules do not end up containing two different versions of the same logic.

One important distinction: your notebooks (`01`–`10`) are where we explore, experiment and validate the approach. The `.py` files will contain the reusable code that can eventually run the complete pipeline without depending on manually executing notebooks.

## **1. What each Python file will do**

### `api/`

| File      | Responsibility                                                                                                                                  |
| --------- | ----------------------------------------------------------------------------------------------------------------------------------------------- |
| `main.py` | Entry point for the prediction API. Accepts input data, calls the inference module, and returns the predicted failure risk and relevant output. |

For example, eventually an API request might contain an engine's latest sensor readings and operating settings. `main.py` passes that information to `predict.py` and returns a probability.

### `src/data/`

**1.&#x20;**`download_data.py`

Data acquisition

- Downloads the NASA C-MAPSS dataset, if it is not already available.
- Extracts the downloaded archive.
- Checks whether the expected FD001–FD004 files exist.
- Keeps raw data in `data/raw/`.
- Avoids overwriting existing data unnecessarily.

**2.&#x20;**`preprocessing.py`

Data preparation

- Reads the raw C-MAPSS text files.
- Assigns the correct column names.
- Handles data types and missing-value checks.
- Calculates training RUL from engine cycle information.
- Aligns the test RUL labels with the final observed cycle of each engine.
- Prepares consistent datasets for feature engineering and modelling.

These two files form the beginning of the pipeline.

### `src/features/`

**3.&#x20;**`feature_engineering.py`

Feature creation

This file converts the prepared raw data into model-ready features.

It will contain reusable functions for:

- Creating the 30-cycle failure horizon target.
- Calculating rolling sensor statistics, where appropriate.
- Creating lag or trend features, if retained in the final feature set.
- Selecting and validating model features.
- Ensuring that training and inference use the same feature definitions.

An important rule: we must not use future engine cycles to calculate features for an earlier prediction point. That would introduce data leakage.

### `src/models/`

These three files form the modelling layer.

**4.&#x20;**`train_xgboost.py`

Model training

- Loads the engineered training data.
- Separates features and target.
- Performs engine-level training and validation splits.
- Trains the primary XGBoost classifier.
- Handles class imbalance.
- Calculates initial performance metrics.
- Saves the trained model and relevant metadata under `models/`.

**5.&#x20;**`calibrate_model.py`

Probability calibration

- Loads the trained XGBoost model.
- Generates predictions on a separate calibration dataset.
- Fits a sigmoid/Platt calibration model.
- Compares calibrated and uncalibrated probabilities.
- Calculates Brier score and calibration-related metrics.
- Saves the calibrated model bundle.

This is particularly important because our project is not just trying to classify an engine as high-risk or low-risk. We want its predicted probability to be meaningful.

**6.&#x20;**`evaluate_model.py`

Model evaluation

- Loads the trained and calibrated models.
- Evaluates performance on validation and test data.
- Calculates precision, recall, F1, ROC-AUC and PR-AUC.
- Generates confusion matrices and classification reports.
- Calculates probability-related metrics such as Brier score.
- Produces evaluation reports for comparison.

It should distinguish between validation metrics calculated on held-out engine-cycle observations and final test metrics calculated at each test engine's final observed cycle.

### `src/explainability/`

**7.&#x20;**`shap_analysis.py`

Model explainability

This file will help us understand *why* the model predicts higher failure risk.

It will:

- Calculate SHAP values.
- Generate global feature importance.
- Generate SHAP summary plots.
- Explain individual predictions.
- Identify which sensor readings and engineered features contribute to a higher predicted risk.

This gives the project an additional layer beyond simply reporting model accuracy.

### `src/inference/`

**8.&#x20;**`predict.py`

Prediction pipeline

This is the reusable prediction function.

It will:

- Load the saved model and calibration artefacts.
- Accept new engine data.
- Apply the same feature engineering and preprocessing used during training.
- Generate the raw XGBoost probability.
- Apply probability calibration.
- Return the final probability and risk classification.

For example, it could return:

```python
{
    "engine_id": 101,
    "failure_probability": 0.82,
    "risk_category": "High"
}
```

The numbers above are illustrative, not actual model results.

### `tests/`

These files check that our modules work correctly.

| File                    | What it tests                                                                      |
| ----------------------- | ---------------------------------------------------------------------------------- |
| `test_preprocessing.py` | Data loading, column names, RUL calculations, label alignment and data validation. |
| `test_features.py`      | Feature generation, expected columns, data types and leakage-related checks.       |
| `test_predictions.py`   | Model loading, prediction output, probability ranges and prediction consistency.   |

We should use `pytest` for these tests.

## **2. The order in which I would construct them**

Here is the sequence I recommend:

## **Python implementation roadmap**

1. `src/data/download_data.py`

   Establish the raw data acquisition and directory conventions.
2. `src/data/preprocessing.py`

   Build the common data-loading and preparation functions.
3. `src/features/feature_engineering.py`

   Reproduce the validated feature engineering from Notebook 04.
4. `src/models/train_xgboost.py`

   Reproduce the primary model training from Notebook 06.
5. `src/models/calibrate_model.py`

   Reproduce the probability calibration from Notebook 07.
6. `src/models/evaluate_model.py`

   Consolidate the evaluation logic from Notebooks 05, 06 and 10.
7. `src/explainability/shap_analysis.py`

   Add global and individual prediction explanations.
8. `src/inference/predict.py`

   Create the reusable end-to-end prediction function.
9. `api/main.py`

   Expose the prediction function through an API.
10. **The three test files**

    Test each layer and the end-to-end prediction flow.

We can write tests alongside their corresponding modules rather than waiting until the very end. That will catch problems earlier.

## **3. How all these files connect**

This is the overall architecture I have in mind:

**NASA C-MAPSS raw dataset**

FD001–FD004

**download_data.py → preprocessing.py**

**feature_engineering.py**

**train_xgboost.py**

**calibrate_model.py**

**evaluate_model.py**

Performance and calibration

**shap_analysis.py**

Model explanations

**predict.py**

Reusable prediction pipeline

**api/main.py**

Prediction endpoint

## **4. One architectural decision before we start**

I don't want us to blindly copy notebook code into Python files. That would create a repository with duplicated logic and make future maintenance difficult.

Instead, we'll follow three principles:

1. **Notebooks demonstrate the experiments.** They preserve exploration, plots, comparisons and reasoning.
2. **Python modules implement reusable logic.** They contain functions and classes that can be imported and tested.
3. **The API uses the inference module.** It should not independently implement preprocessing, feature engineering or model calibration.

For this project, I also want to keep the 30-cycle horizon, engine-level splitting and calibration methodology consistent across the modules. We must preserve the distinction between simulated C-MAPSS benchmark results and actual aircraft fleet performance.

## **5. Let's start with&#x20;**`download_data.py`

I suggest we build one file at a time, with:

- Complete, runnable Python code.
- Clear function-level documentation.
- Type hints.
- Error handling.
- Logging rather than relying on print statements.
- A short explanation of every function.
- A small test where appropriate.

**First, one question:** have you already downloaded all four C-MAPSS subsets (FD001, FD002, FD003 and FD004) into `data/raw/`, or are the files still nested inside a `CMAPSSData` subfolder?

That will determine how we implement the data-acquisition and path-detection logic.