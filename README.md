# ⚡ EnergyWise AI – Electricity Consumption Prediction System

An end-to-end Machine Learning project that analyzes historical household electricity consumption, discovers usage patterns, and predicts the next electricity measurement.

Built using Python, Pandas, NumPy, Scikit-learn, Matplotlib, and Streamlit.

---

## 📌 Project Overview

**EnergyWise AI** is a Machine Learning-based electricity consumption analysis and prediction system.

The project processes historical household electricity data, performs Exploratory Data Analysis (EDA), engineers time-based features, trains a regression model, and presents insights through an interactive Streamlit dashboard.

### ✨ Key Features

- Historical electricity consumption analysis.
- Data cleaning and preprocessing.
- Time-based feature engineering.
- Hourly, daily, weekly, and monthly consumption visualizations.
- Electricity consumption prediction.
- Machine Learning model evaluation.
- Baseline model comparison.
- Interactive Streamlit dashboard.

---

## 🔄 End-to-End Project Workflow

The following diagram illustrates the complete Machine Learning pipeline.

```mermaid
flowchart TD
    A["📂 Raw Electricity Dataset"] --> B["🧹 Data Preprocessing"]

    B --> B1["Handle Missing Values"]
    B1 --> B2["Convert Date and Time"]
    B2 --> B3["Clean and Sort Records"]

    B3 --> C["⚙️ Feature Engineering"]

    C --> C1["Extract Time Features"]
    C1 --> C2["Create Target Variable"]
    C2 --> C3["Prepare ML Features"]

    C3 --> D["📊 Exploratory Data Analysis"]

    D --> D1["Daily Consumption"]
    D --> D2["Hourly Consumption"]
    D --> D3["Weekly Consumption"]
    D --> D4["Monthly Consumption"]

    D1 --> E["🤖 Model Training"]
    D2 --> E
    D3 --> E
    D4 --> E

    E --> E1["Chronological Train-Test Split"]
    E1 --> E2["Persistence Baseline"]
    E2 --> E3["HistGradientBoosting Regressor"]

    E3 --> F["📈 Model Evaluation"]

    F --> F1["MAE"]
    F --> F2["RMSE"]
    F --> F3["R² Score"]

    F1 --> G["🚀 Streamlit Dashboard"]
    F2 --> G
    F3 --> G

    G --> G1["Dashboard Overview"]
    G --> G2["Consumption Analysis"]
    G --> G3["Electricity Prediction"]
    G --> G4["Model Performance"]
```

### Project Pipeline

| Stage | Description |
|---|---|
| Data Collection | Download historical household electricity data |
| Preprocessing | Clean data, handle missing values, and process timestamps |
| Feature Engineering | Extract date and time features and create the prediction target |
| EDA | Analyze consumption patterns through visualizations |
| Model Training | Train a regression model and persistence baseline |
| Evaluation | Compare predictions using MAE, RMSE, and R² |
| Deployment | Present results through an interactive Streamlit dashboard |

---

## 📊 Dataset Information

**Dataset:** Individual Household Electric Power Consumption

**Source:** [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption)

**Dataset ID:** 235

| Property | Description |
|---|---|
| Location | France |
| Start Date | 16 December 2006 |
| End Date | 26 November 2010 |
| Original Records | 2,075,259 |
| Data Frequency | Approximately one-minute intervals |
| Data Type | Household electricity consumption |

### Dataset Features

- `Global_active_power`
- `Global_reactive_power`
- `Voltage`
- `Global_intensity`
- `Sub_metering_1`
- `Sub_metering_2`
- `Sub_metering_3`

The dataset contains historical electricity consumption measurements from a single household.

**Note:** This project uses historical data. It does not provide real-time electricity monitoring.

---

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Pandas | Data manipulation and preprocessing |
| NumPy | Numerical operations |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Scikit-learn | Machine Learning |
| Streamlit | Interactive dashboard |
| Joblib | Model serialization |

---

## 🧠 Machine Learning Approach

### Algorithm

**HistGradientBoostingRegressor**

A gradient boosting regression algorithm used to learn patterns from historical electricity measurements and predict the next measurement.

### Baseline Comparison

The trained model is compared against a persistence baseline.

The baseline predicts the next measurement using the current `Global_active_power` value.

### Model Evaluation Results

| Model | MAE | RMSE | R² Score |
|---|---:|---:|---:|
| Baseline | 0.070069 | 0.220721 | 0.936453 |
| HistGradientBoosting | 0.080385 | 0.212770 | 0.940948 |

### Results Analysis

- HistGradientBoosting achieves a better RMSE.
- HistGradientBoosting achieves a better R² score.
- The baseline achieves a better MAE.
- The Machine Learning model does not outperform the baseline on every metric.

This comparison demonstrates why multiple evaluation metrics are important when assessing regression models.

---

## 📸 Application Screenshots

### 1. Dashboard Overview

Displays electricity consumption information and a preview of the dataset.

![Dashboard Overview](screenshots/dashboard_overview.png)

### 2. Consumption Analysis

Visualizes electricity consumption patterns across different time periods.

![Consumption Analysis](screenshots/consumption_analysis.png)

### 3. Electricity Prediction

Allows users to enter electricity-related input features and generate a prediction.

![Electricity Prediction](screenshots/prediction.png)

### 4. Model Performance

Displays model evaluation metrics and prediction comparisons.

![Model Performance](screenshots/model_performance.png)

### 5. Actual vs Predicted

Visual comparison between actual and predicted electricity consumption.

![Actual vs Predicted](outputs/plots/actual_vs_predicted.png)

---

## 📂 Project Structure

```text
EnergyWise-AI/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│   ├── evaluation_results.csv
│   └── predictions.csv
│
├── outputs/
│   └── plots/
│       ├── actual_vs_predicted.png
│       ├── daily_consumption.png
│       ├── hourly_consumption.png
│       ├── model_comparison.png
│       ├── monthly_consumption.png
│       ├── prediction_errors.png
│       └── weekly_consumption.png
│
├── screenshots/
│   ├── dashboard_overview.png
│   ├── consumption_analysis.png
│   ├── prediction.png
│   └── model_performance.png
│
└── src/
    ├── preprocessing.py
    ├── features.py
    ├── visualization.py
    ├── train.py
    └── evaluate.py
```

**Note:** The raw dataset, processed datasets, and trained `.pkl` model are excluded from GitHub to avoid uploading large generated files. They are created locally by following the execution steps below.

---

## ⚙️ Installation and Execution

### 1. Clone the Repository

```bash
git clone https://github.com/21vicky/EnergyWise-AI.git
cd EnergyWise-AI
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

### 3. Activate the Environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Download the Dataset

Download the Individual Household Electric Power Consumption dataset from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption).

Extract the file:

```text
household_power_consumption.txt
```

Place it inside:

```text
data/raw/
```

### 6. Run Data Preprocessing

```bash
python src/preprocessing.py
```

### 7. Perform Feature Engineering

```bash
python src/features.py
```

### 8. Generate Visualizations

```bash
python src/visualization.py
```

### 9. Train the Machine Learning Model

```bash
python src/train.py
```

### 10. Evaluate the Model

```bash
python src/evaluate.py
```

### 11. Launch the Streamlit Dashboard

```bash
streamlit run app.py
```

---

## 📈 Evaluation Metrics Explained

| Metric | Meaning |
|---|---|
| MAE | Average absolute difference between actual and predicted values |
| RMSE | Penalizes larger prediction errors more heavily |
| R² Score | Measures how well the model explains variation in the target |

---

## ⚠️ Limitations

- The dataset represents one household in France.
- The data is historical, not real-time.
- The model predicts the next original one-minute measurement.
- The training pipeline downsamples the dataset for computational efficiency.
- The model's results should not be interpreted as production-grade electricity forecasting.
- Missing-value interpolation is performed before the chronological train-test split, which may introduce future-information leakage.
- Further validation is required before using this approach in real-world energy systems.

---

## 🎯 Learning Outcomes

Through this project, I practiced:

- Working with a large real-world dataset.
- Handling missing values in time-series data.
- Date and time feature engineering.
- Exploratory Data Analysis.
- Regression model development.
- Chronological model evaluation.
- Comparing Machine Learning models against a baseline.
- Evaluating models using multiple regression metrics.
- Building an interactive Streamlit application.
- Organizing an end-to-end Machine Learning project.

---

## 👨‍💻 Author

**Vignesh U.**

GitHub: [21vicky](https://github.com/21vicky)

Project: **EnergyWise AI**

**Day 26 – 30 Days of AI/ML Projects** ⚡