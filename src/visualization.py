import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Load dataset
print("Loading energy dataset...")

df = pd.read_csv(
    "data/processed/energy_features.csv",
    parse_dates=["Datetime"]
)

# Create output directory
os.makedirs("outputs/plots", exist_ok=True)

sns.set_theme(style="whitegrid")

# 1. Electricity consumption over time
print("Creating consumption trend...")

daily_power = (
    df.set_index("Datetime")["Global_active_power"]
    .resample("D")
    .mean()
)

plt.figure(figsize=(14, 5))
daily_power.plot()

plt.title("Daily Electricity Consumption")
plt.xlabel("Date")
plt.ylabel("Global Active Power (kW)")
plt.tight_layout()

plt.savefig("outputs/plots/daily_consumption.png")
plt.close()

# 2. Hourly consumption
print("Creating hourly consumption chart...")

hourly_power = df.groupby("Hour")[
    "Global_active_power"
].mean()

plt.figure(figsize=(10, 5))
sns.lineplot(x=hourly_power.index, y=hourly_power.values)

plt.title("Average Electricity Consumption by Hour")
plt.xlabel("Hour of Day")
plt.ylabel("Average Global Active Power (kW)")
plt.tight_layout()

plt.savefig("outputs/plots/hourly_consumption.png")
plt.close()

# 3. Weekly consumption
print("Creating weekly consumption chart...")

weekly_power = df.groupby("DayOfWeek")[
    "Global_active_power"
].mean()

plt.figure(figsize=(10, 5))
sns.barplot(x=weekly_power.index, y=weekly_power.values)

plt.title("Average Electricity Consumption by Day")
plt.xlabel("Day of Week (0 = Monday)")
plt.ylabel("Average Global Active Power (kW)")
plt.tight_layout()

plt.savefig("outputs/plots/weekly_consumption.png")
plt.close()

# 4. Monthly consumption
print("Creating monthly consumption chart...")

monthly_power = df.groupby("Month")[
    "Global_active_power"
].mean()

plt.figure(figsize=(10, 5))
sns.barplot(x=monthly_power.index, y=monthly_power.values)

plt.title("Average Electricity Consumption by Month")
plt.xlabel("Month")
plt.ylabel("Average Global Active Power (kW)")
plt.tight_layout()

plt.savefig("outputs/plots/monthly_consumption.png")
plt.close()

print("\nAll visualizations generated successfully!")

print("Saved charts in outputs/plots/")
