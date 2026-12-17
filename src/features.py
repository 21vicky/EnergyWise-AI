import pandas as pd
import os

# Load processed dataset
print("Loading processed electricity dataset...")

df = pd.read_csv(
    "data/processed/energy_cleaned.csv",
    parse_dates=["Datetime"]
)

print("Original Shape:", df.shape)

# Handle missing values
print("\nMissing values before cleaning:")
print(df.isnull().sum())

# Time-based interpolation for numeric columns
numeric_columns = df.select_dtypes(
    include=["number"]
).columns

df[numeric_columns] = df[numeric_columns].interpolate(
    method="linear",
    limit_direction="both"
)

print("\nMissing values after cleaning:")
print(df.isnull().sum())

# Feature Engineering
print("\nCreating time-based features...")

df["Year"] = df["Datetime"].dt.year
df["Month"] = df["Datetime"].dt.month
df["Day"] = df["Datetime"].dt.day
df["Hour"] = df["Datetime"].dt.hour
df["Minute"] = df["Datetime"].dt.minute
df["DayOfWeek"] = df["Datetime"].dt.dayofweek
df["DayOfYear"] = df["Datetime"].dt.dayofyear
df["IsWeekend"] = (
    df["DayOfWeek"] >= 5
).astype(int)

# Create target variable
df["Target_Global_Active_Power"] = df[
    "Global_active_power"
].shift(-1)

# Remove final row with missing target
df.dropna(inplace=True)

# Save cleaned dataset
os.makedirs("data/processed", exist_ok=True)

df.to_csv(
    "data/processed/energy_features.csv",
    index=False
)

print("\n========== FEATURE ENGINEERING RESULTS ==========")

print("Final Shape:", df.shape)

print("\nFeatures:")
print(df.columns.tolist())

print("\nMissing Values:", df.isnull().sum().sum())

print("\nSaved: data/processed/energy_features.csv")

print("\nFeature engineering completed successfully!")
