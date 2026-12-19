<div align="center">

<img src="assets/banner.svg" alt="EnergyWise AI" width="100%"/>

<a href="https://github.com/21vicky/EnergyWise-AI">
  <img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=600&size=20&duration=3000&pause=1000&color=FBBF24&center=true&vCenter=true&width=760&height=45&lines=Analyze+4+years+of+household+electricity+data;Discover+hourly%2C+daily%2C+weekly+and+monthly+patterns;Predict+the+next+electricity+measurement;Compare+ML+against+a+persistence+baseline" alt="Typing animation" />
</a>

<p>
  <img src="https://img.shields.io/badge/Python-3.x-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white" alt="Pandas"/>
  <img src="https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white" alt="NumPy"/>
  <img src="https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" alt="Scikit-learn"/>
  <img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Streamlit"/>
</p>

<p>
  <a href="#-overview">Overview</a> •
  <a href="#-pipeline">Pipeline</a> •
  <a href="#-dataset">Dataset</a> •
  <a href="#-model-results">Results</a> •
  <a href="#-screenshots">Screenshots</a> •
  <a href="#%EF%B8%8F-run-it-locally">Run it</a> •
  <a href="#%EF%B8%8F-limitations">Limitations</a>
</p>

<sub>⚡ <b>Day 26</b> of my <b>30 Days of AI/ML Projects</b> challenge</sub>

</div>

---

## 🎯 Overview

**EnergyWise AI** is an end-to-end Machine Learning project that analyzes historical household electricity consumption, discovers usage patterns, and predicts the next electricity measurement.

It processes the data, performs Exploratory Data Analysis (EDA), engineers time-based features, trains a regression model, and presents everything through an interactive Streamlit dashboard.

### ✨ Key Features

| | Feature |
|---|---|
| 🧹 | Data cleaning and preprocessing |
| 🕒 | Time-based feature engineering |
| 📊 | Hourly, daily, weekly and monthly consumption visualizations |
| 🔮 | Electricity consumption prediction |
| 🏁 | Baseline model comparison |
| 📈 | Model evaluation with MAE, RMSE and R² |
| 🖥️ | Interactive Streamlit dashboard |

## 🔄 Pipeline

<div align="center">
  <img src="assets/flow.svg" alt="EnergyWise AI pipeline" width="100%"/>
</div>

<details>
<summary><b>🔍 Show the detailed workflow diagram</b></summary>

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

</details>

| Stage | Description |
|---|---|
| 📥 Data Collection | Download historical household electricity data |
| 🧹 Preprocessing | Clean data, handle missing values, and process timestamps |
| ⚙️ Feature Engineering | Extract date and time features and create the prediction target |
| 📊 EDA | Analyze consumption patterns through visualizations |
| 🤖 Model Training | Train a regression model and a persistence baseline |
| 📈 Evaluation | Compare predictions using MAE, RMSE, and R² |
| 🚀 Deployment | Present results through an interactive Streamlit dashboard |

---

## 📊 Dataset

**Individual Household Electric Power Consumption** from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption) (Dataset ID: 235).

<div align="center">

| 📍 Location | 📅 Period | 🗂️ Records | ⏱️ Frequency |
|:---:|:---:|:---:|:---:|
| France | 16 Dec 2006 → 26 Nov 2010 | 2,075,259 | ~1 minute |

</div>

**Features:** `Global_active_power` · `Global_reactive_power` · `Voltage` · `Global_intensity` · `Sub_metering_1` · `Sub_metering_2` · `Sub_metering_3`

> **Note:** The dataset contains historical measurements from a single household. This project does not provide real-time electricity monitoring.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| 🐍 Python | Main programming language |
| 🐼 Pandas | Data manipulation and preprocessing |
| 🔢 NumPy | Numerical operations |
| 📉 Matplotlib | Data visualization |
| 🎨 Seaborn | Statistical visualization |
| 🤖 Scikit-learn | Machine Learning |
| 🖥️ Streamlit | Interactive dashboard |
| 💾 Joblib | Model serialization |

---

## 🧠 Model Results

**Algorithm:** `HistGradientBoostingRegressor`, a gradient boosting algorithm that learns patterns from historical electricity measurements to predict the next one.

**Baseline:** a persistence model that predicts the next measurement using the current `Global_active_power` value.

| Model | MAE ↓ | RMSE ↓ | R² ↑ |
|---|---:|---:|---:|
| Persistence Baseline | **0.070069** | 0.220721 | 0.936453 |
| HistGradientBoosting | 0.080385 | **0.212770** | **0.940948** |

### 💡 What this tells us

- ✅ HistGradientBoosting achieves a better **RMSE**.
- ✅ HistGradientBoosting achieves a better **R²** score.
- ⚠️ The baseline achieves a better **MAE**.
- The Machine Learning model does **not** outperform the baseline on every metric. This is exactly why multiple evaluation metrics matter when assessing regression models.

### 📏 Metrics explained

| Metric | Meaning |
|---|---|
| MAE | Average absolute difference between actual and predicted values |
| RMSE | Penalizes larger prediction errors more heavily |
| R² Score | Measures how well the model explains variation in the target |

---

## 📸 Screenshots

<table>
  <tr>
    <td align="center"><b>📋 Dashboard Overview</b><br/><sub>Consumption information and dataset preview</sub><br/><img src="screenshots/dashboard_overview.png" alt="Dashboard Overview"/></td>
    <td align="center"><b>📊 Consumption Analysis</b><br/><sub>Patterns across different time periods</sub><br/><img src="screenshots/consumption_analysis.png" alt="Consumption Analysis"/></td>
  </tr>
  <tr>
    <td align="center"><b>🔮 Electricity Prediction</b><br/><sub>Enter input features and generate a prediction</sub><br/><img src="screenshots/prediction.png" alt="Electricity Prediction"/></td>
    <td align="center"><b>📈 Model Performance</b><br/><sub>Evaluation metrics and prediction comparisons</sub><br/><img src="screenshots/model_performance.png" alt="Model Performance"/></td>
  </tr>
</table>

### 🎯 Actual vs Predicted

<div align="center">
  <img src="outputs/plots/actual_vs_predicted.png" alt="Actual vs Predicted" width="85%"/>
</div>

---

## 📂 Project Structure

<details>
<summary><b>Click to expand</b></summary>

```text
EnergyWise-AI/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── assets/                 # README banner and pipeline animation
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

</details>

> **Note:** The raw dataset, processed datasets, and trained `.pkl` model are excluded from GitHub to avoid uploading large generated files. They are created locally by following the steps below.

## ▶️ Run It Locally

```bash
# 1. Clone
git clone https://github.com/21vicky/EnergyWise-AI.git
cd EnergyWise-AI

# 2. Create and activate a virtual environment
python -m venv venv
.\venv\Scripts\Activate.ps1      # Windows PowerShell

# 3. Install dependencies
pip install -r requirements.txt
```

**4. Download the dataset** from the [UCI repository](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption), extract `household_power_consumption.txt`, and place it in `data/raw/`.

**5. Run the pipeline**

```bash
python src/preprocessing.py     # clean and process the data
python src/features.py          # feature engineering
python src/visualization.py     # generate EDA plots
python src/train.py             # train the model
python src/evaluate.py          # evaluate against the baseline
```

**6. Launch the dashboard**

```bash
streamlit run app.py
```

---

## ⚠️ Limitations

- The dataset represents one household in France.
- The data is historical, not real-time.
- The model predicts the next original one-minute measurement.
- The training pipeline downsamples the dataset for computational efficiency.
- The model's results should not be interpreted as production-grade electricity forecasting.
- Missing-value interpolation is performed before the chronological train-test split, which may introduce future-information leakage.
- Further validation is required before using this approach in real-world energy systems.

## 🎓 Learning Outcomes

- [x] Working with a large real-world dataset
- [x] Handling missing values in time-series data
- [x] Date and time feature engineering
- [x] Exploratory Data Analysis
- [x] Regression model development
- [x] Chronological model evaluation
- [x] Comparing Machine Learning models against a baseline
- [x] Evaluating models using multiple regression metrics
- [x] Building an interactive Streamlit application
- [x] Organizing an end-to-end Machine Learning project

## 👨‍💻 Author

<table>
  <tr>
    <td>
      <b>Vignesh U</b><br/>
      Full Stack Developer & Data Analyst<br/>
      <sub>⚡ Day 26 · 30 Days of AI/ML Projects</sub><br/><br/>
      <a href="https://github.com/21vicky"><img src="https://img.shields.io/badge/GitHub-21vicky-181717?style=flat-square&logo=github"/></a>
      <a href="https://linkedin.com/in/vignesh1121"><img src="https://img.shields.io/badge/LinkedIn-vignesh1121-0A66C2?style=flat-square&logo=linkedin&logoColor=white"/></a>
    </td>
  </tr>
</table>

<div align="center">

⭐ **If you found this project useful, consider giving it a star!** ⭐

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:fbbf24,100:22d3ee&height=100&section=footer" width="100%" alt=""/>

</div>
