# ⚡ EnergyWise AI – Electricity Consumption Prediction System

An end-to-end Machine Learning project that analyzes historical household electricity consumption, identifies usage patterns, and predicts the next electricity measurement using Python and Scikit-learn.

Built with Python, Pandas, NumPy, Matplotlib, Scikit-learn, and Streamlit.

---

## 📌 Project Overview

EnergyWise AI is a Machine Learning-based electricity consumption analysis and prediction system.

The project processes historical household electricity data, performs exploratory data analysis, engineers useful time-based features, trains a regression model, and presents the results through an interactive Streamlit dashboard.

### Key Features

- Historical electricity consumption analysis.
- Data cleaning and preprocessing.
- Time-based feature engineering.
- Hourly, daily, weekly, and monthly consumption visualization.
- Electricity consumption prediction.
- Machine Learning model evaluation.
- Baseline model comparison.
- Interactive Streamlit dashboard.

---

## 🔄 Project Workflow

The project follows an end-to-end Machine Learning pipeline.

```text
             RAW DATASET
                  |
                  v
        DATA PREPROCESSING
        - Load electricity data
        - Handle missing values
        - Convert date and time
        - Sort records
                  |
                  v
        FEATURE ENGINEERING
        - Extract time features
        - Create target variable
        - Prepare ML features
                  |
                  v
       EXPLORATORY DATA ANALYSIS
        - Daily consumption
        - Hourly consumption
        - Weekly consumption
        - Monthly consumption
                  |
                  v
          MODEL TRAINING
        - Chronological split
        - Baseline model
        - HistGradientBoosting
                  |
                  v
          MODEL EVALUATION
        - MAE
        - RMSE
        - R² Score
        - Prediction comparison
                  |
                  v
        STREAMLIT DASHBOARD
        - Overview
        - Consumption Analysis
        - Prediction
        - Model Performance
```

---

## 📊 Dataset Information

**Dataset:** Individual Household Electric Power Consumption

**Source:** UCI Machine Learning Repository  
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

- Global_active_power
- Global_reactive_power
- Voltage
- Global_intensity
- Sub_metering_1
- Sub_metering_2
- Sub_metering_3

The dataset contains historical electricity consumption measurements from a single household.

**Note:** This project uses historical data and does not provide real-time electricity monitoring.

---

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Pandas | Data manipulation |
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

The baseline predicts the next measurement using the current Global Active Power value.

### Evaluation Results

| Model | MAE | RMSE | R² Score |
|---|---:|---:|---:|
| Baseline | 0.070069 | 0.220721 | 0.936453 |
| HistGradientBoosting | 0.080385 | 0.212770 | 0.940948 |

### Observations

- HistGradientBoosting achieves a better RMSE.
- HistGradientBoosting achieves a better R² score.
- The baseline achieves a better MAE.
- The Machine Learning model does not outperform the baseline on every metric.

The results demonstrate why multiple evaluation metrics are important when comparing regression models.

---

## 📸 Application Screenshots

### 1. Dashboard Overview

The overview page displays electricity consumption information and a preview of the dataset.

![Dashboard Overview](screenshots/dashboard_overview.png)

### 2. Consumption Analysis

Visualizes electricity consumption patterns across different time periods.

![Consumption Analysis](screenshots/consumption_analysis.png)

### 3. Electricity Prediction

Allows users to enter electricity-related input features and generate a prediction for the next measurement.

![Prediction](screenshots/prediction.png)

### 4. Model Performance

Displays model evaluation metrics and prediction comparisons.

![Model Performance](screenshots/model_performance.png)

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
│   ├── energy_model.pkl
│   ├── evaluation_results.csv
│   └── predictions.csv
│
├── outputs/
│   └── plots/
│       ├── actual_vs_predicted.png
│       ├── model_comparison.png
│       └── prediction_errors.png
│
├── screenshots/
│   ├── dashboard_overview.png
│   ├── consumption_analysis.png
│   ├── prediction.png
│   ├── model_performance.png
│   └── actual_vs_predicted.png
│
└── src/
    ├── preprocessing.py
    ├── features.py
    ├── visualization.py
    ├── train.py
    └── evaluate.py
```

---

## ⚙️ Installation and Execution

### 1. Clone the repository

```bash
git clone https://github.com/21vicky/EnergyWise-AI.git
```

```bash
cd EnergyWise-AI
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the virtual environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Download the dataset

Download the Individual Household Electric Power Consumption dataset from the UCI Machine Learning Repository.

Extract:

```text
household_power_consumption.txt
```

Place it inside:

```text
data/raw/
```

### 6. Run data preprocessing

```bash
python src/preprocessing.py
```

### 7. Perform feature engineering

```bash
python src/features.py
```

### 8. Generate visualizations

```bash
python src/visualization.py
```

### 9. Train the Machine Learning model

```bash
python src/train.py
```

### 10. Evaluate the model

```bash
python src/evaluate.py
```

### 11. Launch the Streamlit dashboard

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
- The model predicts the next one-minute measurement.
- The training pipeline downsamples the dataset for computational efficiency.
- Results should not be interpreted as production-grade electricity forecasting.
- The dataset and model require additional validation before deployment in real-world energy systems.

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
- Building an interactive Streamlit application.
- Organizing an end-to-end Machine Learning project.

---

## 👨‍💻 Author

**Vignesh U.**

GitHub: 21vicky

Project: EnergyWise AI

**Day 26 – 30 Days of AI/ML Projects**