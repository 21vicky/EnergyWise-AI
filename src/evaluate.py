import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import os

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

print("Loading evaluation data...")

columns = [
    "Global_active_power",
    "Global_reactive_power",
    "Voltage",
    "Global_intensity",
    "Sub_metering_1",
    "Sub_metering_2",
    "Sub_metering_3",
    "Year",
    "Month",
    "Day",
    "Hour",
    "Minute",
    "DayOfWeek",
    "DayOfYear",
    "IsWeekend",
    "Target_Global_Active_Power"
]

df = pd.read_csv(
    "data/processed/energy_features.csv",
    usecols=columns
)

df = df.iloc[::8].copy()

X = df.drop(
    columns=["Target_Global_Active_Power"]
)

y = df["Target_Global_Active_Power"]

# Same chronological split
split_index = int(len(df) * 0.80)

X_test = X.iloc[split_index:]
y_test = y.iloc[split_index:]

# Load trained model
model = joblib.load("models/energy_model.pkl")

# Predictions
predictions = model.predict(X_test)

baseline = X_test["Global_active_power"].values

# Metrics
results = {
    "Model": ["Baseline", "HistGradientBoosting"],
    "MAE": [
        mean_absolute_error(y_test, baseline),
        mean_absolute_error(y_test, predictions)
    ],
    "RMSE": [
        np.sqrt(mean_squared_error(y_test, baseline)),
        np.sqrt(mean_squared_error(y_test, predictions))
    ],
    "R2": [
        r2_score(y_test, baseline),
        r2_score(y_test, predictions)
    ]
}

results_df = pd.DataFrame(results)

print("\n========== MODEL COMPARISON ==========")
print(results_df.to_string(index=False))

# Create output folder
os.makedirs("outputs/plots", exist_ok=True)

# Actual vs Predicted
plt.figure(figsize=(12, 5))

plt.plot(
    y_test.iloc[:300].values,
    label="Actual",
    linewidth=2
)

plt.plot(
    predictions[:300],
    label="Predicted",
    alpha=0.8
)

plt.title("Actual vs Predicted Electricity Consumption")
plt.xlabel("Test Samples")
plt.ylabel("Global Active Power (kW)")
plt.legend()
plt.tight_layout()

plt.savefig("outputs/plots/actual_vs_predicted.png")
plt.close()

# Model comparison
results_df.set_index("Model")[
    ["MAE", "RMSE", "R2"]
].plot(
    kind="bar",
    figsize=(10, 5)
)

plt.title("Model Performance Comparison")
plt.ylabel("Metric Value")
plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig("outputs/plots/model_comparison.png")
plt.close()

# Prediction errors
errors = y_test.values - predictions

plt.figure(figsize=(10, 5))

plt.hist(errors, bins=50)

plt.title("Prediction Error Distribution")
plt.xlabel("Prediction Error (kW)")
plt.ylabel("Frequency")
plt.tight_layout()

plt.savefig("outputs/plots/prediction_errors.png")
plt.close()

# Save predictions
prediction_df = pd.DataFrame({
    "Actual": y_test.values,
    "Predicted": predictions,
    "Baseline": baseline,
    "Error": errors
})

prediction_df.to_csv(
    "models/predictions.csv",
    index=False
)

print("\nEvaluation completed successfully!")
print("Charts saved in outputs/plots/")
print("Predictions saved in models/predictions.csv")
