import pandas as pd
import numpy as np
import os
import joblib

from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

print("Loading energy dataset...")

# Load only required columns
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

print("Original Dataset Shape:", df.shape)

# Reduce dataset size for laptop memory
# Keep every 8th observation
df = df.iloc[::8].copy()

print("Training Dataset Shape:", df.shape)

# Features and target
X = df.drop(
    columns=["Target_Global_Active_Power"]
)

y = df["Target_Global_Active_Power"]

# Chronological train-test split
split_index = int(len(df) * 0.80)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

print("\nTraining Records:", len(X_train))
print("Testing Records:", len(X_test))

# Train model
print("\nTraining HistGradientBoosting Model...")

model = HistGradientBoostingRegressor(
    max_iter=100,
    max_leaf_nodes=31,
    learning_rate=0.1,
    l2_regularization=1.0,
    random_state=42
)

model.fit(X_train, y_train)

# Predictions
print("\nGenerating predictions...")

predictions = model.predict(X_test)

# Baseline: next value = current value
baseline_predictions = X_test["Global_active_power"].values

# Evaluation function
def evaluate_model(name, actual, predicted):

    mae = mean_absolute_error(actual, predicted)

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

    r2 = r2_score(actual, predicted)

    print(f"\n========== {name} ==========")
    print(f"MAE: {mae:.5f}")
    print(f"RMSE: {rmse:.5f}")
    print(f"R2 Score: {r2:.5f}")

    return {
        "Model": name,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    }

# Evaluate both models
baseline_results = evaluate_model(
    "Baseline Model",
    y_test,
    baseline_predictions
)

model_results = evaluate_model(
    "HistGradientBoosting",
    y_test,
    predictions
)

# Save model
os.makedirs("models", exist_ok=True)

joblib.dump(
    model,
    "models/energy_model.pkl"
)

# Save evaluation results
results = pd.DataFrame([
    baseline_results,
    model_results
])

results.to_csv(
    "models/evaluation_results.csv",
    index=False
)

print("\nModel saved: models/energy_model.pkl")
print("Evaluation saved: models/evaluation_results.csv")

print("\nMODEL TRAINING COMPLETED SUCCESSFULLY!")
