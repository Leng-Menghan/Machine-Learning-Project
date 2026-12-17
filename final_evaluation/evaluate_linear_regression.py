
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# 1. Set project paths
ROOT_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = ROOT_DIR / "models" / "linear_regression_log.pkl"
DATA_DIR = ROOT_DIR / "dataset" / "processed"

REPORT_DIR = ROOT_DIR / "reports"
FIGURE_DIR = REPORT_DIR / "figures"
RESULT_DIR = REPORT_DIR / "results"

FIGURE_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)


# 2. Load trained model
saved_data = joblib.load(MODEL_PATH)

lr_model = saved_data["model"]
features = saved_data["features"]


# 3. Load test data
X_test = pd.read_csv(DATA_DIR / "X_test.csv")
y_test = pd.read_csv(DATA_DIR / "y_test.csv").values.ravel()

X_test = X_test[features]


# 4. Make predictions
test_pred_log = lr_model.predict(X_test)
test_pred = np.expm1(test_pred_log)


# 5. Evaluate model
mae = mean_absolute_error(y_test, test_pred)
mse = mean_squared_error(y_test, test_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, test_pred)

print("\n========== Linear Regression Test Results ==========")
print(f"MAE:  {mae:,.2f}")
print(f"MSE:  {mse:,.2f}")
print(f"RMSE: {rmse:,.2f}")
print(f"R²:   {r2:.4f}")


# 6. Save evaluation results
results = pd.DataFrame([{
    "Model": "Linear Regression (Log Transformation)",
    "MAE": mae,
    "MSE": mse,
    "RMSE": rmse,
    "R2": r2
}])

result_path = RESULT_DIR / "model_comparison.csv"

if result_path.exists():
    old_results = pd.read_csv(result_path)

    old_results = old_results[
        old_results["Model"] != "Linear Regression (Log Transformation)"
    ]

    results = pd.concat([old_results, results], ignore_index=True)

results.to_csv(result_path, index=False)

print(f"\nResults saved to: {result_path}")


# 7. Plot actual vs predicted
plt.figure(figsize=(8, 6))

plt.scatter(y_test, test_pred, alpha=0.6)

min_price = min(y_test.min(), test_pred.min())
max_price = max(y_test.max(), test_pred.max())

plt.plot(
    [min_price, max_price],
    [min_price, max_price],
    color="red",
    linestyle="--",
    label="Perfect Prediction"
)

plt.xlabel("Actual Selling Price")
plt.ylabel("Predicted Selling Price")
plt.title("Linear Regression: Actual vs Predicted (Test Data)")
plt.legend()
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "linear_regression_actual_vs_predicted.png",
    dpi=300
)

plt.show()

print("\nFinal Linear Regression evaluation completed!")
