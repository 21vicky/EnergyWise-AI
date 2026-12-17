import pandas as pd
import os

# Dataset path
DATA_PATH = "data/raw/household_power_consumption.txt"

# Load dataset
print("Loading electricity consumption dataset...")

df = pd.read_csv(
    DATA_PATH,
    sep=";",
    low_memory=False,
    na_values=["?"]
)

print("\n========== DATASET INFORMATION ==========")

# Dataset shape
print("Dataset Shape:", df.shape)

# First five rows
print("\nFirst 5 Rows:")
print(df.head())

# Column information
print("\nColumn Information:")
print(df.info())

# Missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Statistical summary
print("\nStatistical Summary:")
print(df.describe())

# Combine Date and Time
df["Datetime"] = pd.to_datetime(
    df["Date"] + " " + df["Time"],
    format="%d/%m/%Y %H:%M:%S",
    errors="coerce"
)

# Remove original date and time
df.drop(columns=["Date", "Time"], inplace=True)

# Convert numeric columns
for column in df.columns:
    if column != "Datetime":
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

# Sort by datetime
df.sort_values("Datetime", inplace=True)

print("\n========== DATETIME INFORMATION ==========")
print("Start Date:", df["Datetime"].min())
print("End Date:", df["Datetime"].max())

# Save processed data
os.makedirs("data/processed", exist_ok=True)

df.to_csv(
    "data/processed/energy_cleaned.csv",
    index=False
)

print("\nProcessed dataset saved successfully!")
print("Final Shape:", df.shape)
