import calendar
from datetime import date, datetime, time
from pathlib import Path

import altair as alt
import joblib
import pandas as pd
import streamlit as st


# ---------------------------------------------------------------------------
# PAGE CONFIGURATION
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="EnergyWise AI",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="collapsed",
)

BASE = Path(__file__).resolve().parent

DATA_PATH = BASE / "data" / "processed" / "energy_features.csv"
MODEL_PATH = BASE / "models" / "energy_model.pkl"
RESULTS_PATH = BASE / "models" / "evaluation_results.csv"
PREDICTIONS_PATH = BASE / "models" / "predictions.csv"
ERRORS_PLOT = BASE / "outputs" / "plots" / "prediction_errors.png"

TARGET = "Global_active_power"

MONTHS = {i: calendar.month_abbr[i] for i in range(1, 13)}
DAYS = {0: "Mon", 1: "Tue", 2: "Wed", 3: "Thu", 4: "Fri", 5: "Sat", 6: "Sun"}

PAGES = ["Overview", "Consumption Analysis", "Prediction", "Model Performance"]


# ---------------------------------------------------------------------------
# THEMES (light and dark)
# ---------------------------------------------------------------------------

LIGHT = {
    "bg": "#F5F7FA",
    "surface": "#FFFFFF",
    "surface2": "#EEF2F7",
    "text": "#14213D",
    "muted": "#5B6B7F",
    "line": "#E3E8EF",
    "hero": "#14213D",
    "hero-text": "#FFFFFF",
    "hero-sub": "#B8C4D6",
    "teal": "#0F8B8D",
    "amber": "#F5A300",
    "actual": "#14213D",
    "baseline": "#9AA7B8",
    "nav-on-bg": "#14213D",
    "nav-on-text": "#FFFFFF",
    "insight-bg": "#FFF6E0",
    "insight-line": "#F3DDA3",
    "btn-hover": "#DC9200",
}

DARK = {
    "bg": "#0B1220",
    "surface": "#121C30",
    "surface2": "#1A2742",
    "text": "#E8EEF7",
    "muted": "#93A3BA",
    "line": "#24334F",
    "hero": "#16264A",
    "hero-text": "#FFFFFF",
    "hero-sub": "#B8C4D6",
    "teal": "#2DB5B7",
    "amber": "#FFB820",
    "actual": "#E8EEF7",
    "baseline": "#6F7F96",
    "nav-on-bg": "#FFB820",
    "nav-on-text": "#0B1220",
    "insight-bg": "#2A2310",
    "insight-line": "#5A4A1A",
    "btn-hover": "#E5A210",
}


def system_is_dark() -> bool:
    """Start in the same mode as the browser or Streamlit theme, if known."""
    try:
        return st.context.theme.type == "dark"
    except Exception:
        return False


if "theme_mode" not in st.session_state:
    st.session_state["theme_mode"] = "Dark" if system_is_dark() else "Light"

P = DARK if st.session_state["theme_mode"] == "Dark" else LIGHT


# ---------------------------------------------------------------------------
# CUSTOM CSS
# ---------------------------------------------------------------------------

THEME_VARS = (
    ":root, .stApp {"
    + "".join(f"--{name}: {value};" for name, value in P.items())
    + "}"
)

STATIC_CSS = """
.stApp,
.stApp [data-testid="stAppViewContainer"],
.stApp [data-testid="stMain"],
.stApp header[data-testid="stHeader"] {
    background: var(--bg) !important;
    font-family: 'DM Sans', sans-serif;
}

.stApp .block-container {
    padding-top: 1.5rem;
    padding-bottom: 3rem;
    max-width: 1250px;
}

#MainMenu, footer,
[data-testid="stToolbar"],
[data-testid="stDecoration"],
[data-testid="stSidebar"],
[data-testid="stSidebarCollapsedControl"] {
    display: none !important;
}

/* Text colours follow the chosen theme */
.stApp h1, .stApp h2, .stApp h3 {
    font-family: 'Bricolage Grotesque', sans-serif !important;
    color: var(--text) !important;
    letter-spacing: -0.02em;
}
.stApp h3 { font-size: 1.15rem !important; }

.stApp p, .stApp label, .stApp li, .stApp span {
    color: var(--text) !important;
}
.stApp [data-testid="stCaptionContainer"],
.stApp [data-testid="stCaptionContainer"] * {
    color: var(--muted) !important;
}
.stApp hr { border-color: var(--line) !important; }

/* Top bar */
.stApp .topbar {
    display: flex;
    justify-content: space-between;
    align-items: center;
    background: var(--surface);
    border: 1px solid var(--line);
    border-radius: 14px;
    padding: 0.85rem 1.3rem;
    margin-bottom: 0.9rem;
}
.stApp .brand {
    font-family: 'Bricolage Grotesque', sans-serif;
    font-size: 1.45rem;
    font-weight: 700;
    color: var(--text) !important;
}
.stApp .brand-sub { font-size: 0.82rem; color: var(--muted) !important; }
.stApp .chip {
    font-size: 0.8rem;
    font-weight: 600;
    color: var(--muted) !important;
    background: var(--surface2);
    border: 1px solid var(--line);
    border-radius: 999px;
    padding: 0.3rem 0.8rem;
}

/* Pill navigation and theme switch (both are horizontal radios) */
.stApp div[role="radiogroup"] {
    display: flex;
    flex-direction: row;
    flex-wrap: wrap;
    gap: 0.35rem;
    background: var(--surface);
    border: 1px solid var(--line);
    border-radius: 12px;
    padding: 0.4rem;
}
.stApp label[data-baseweb="radio"] {
    background: transparent;
    border-radius: 9px;
    padding: 0.5rem 1.05rem;
    margin: 0 !important;
    cursor: pointer;
    transition: background 0.15s ease;
}
.stApp label[data-baseweb="radio"] > div:has(+ input) { display: none !important; }
.stApp label[data-baseweb="radio"]:hover { background: var(--surface2); }
.stApp label[data-baseweb="radio"] p {
    color: var(--muted) !important;
    font-weight: 600;
    font-size: 0.92rem;
    margin: 0;
}
.stApp label[data-baseweb="radio"]:has(input:checked) { background: var(--nav-on-bg); }
.stApp label[data-baseweb="radio"]:has(input:checked) p {
    color: var(--nav-on-text) !important;
    font-weight: 700;
}
.stApp label[data-baseweb="radio"]:has(input:focus-visible) {
    outline: 3px solid var(--teal);
    outline-offset: 2px;
}

/* Hero */
.stApp .hero {
    display: flex;
    align-items: center;
    gap: 1.2rem;
    background: var(--hero);
    border: 1px solid var(--line);
    border-radius: 16px;
    padding: 1.6rem 2rem;
    margin: 1.3rem 0 1.8rem 0;
}
.stApp .hero-icon {
    flex: none;
    width: 3.1rem;
    height: 3.1rem;
    border-radius: 12px;
    background: var(--amber);
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 1.6rem;
}
.stApp .hero h1 {
    color: var(--hero-text) !important;
    font-size: 1.9rem !important;
    margin: 0 0 0.25rem 0;
    padding: 0;
}
.stApp .hero p {
    color: var(--hero-sub) !important;
    margin: 0;
    font-size: 1.02rem;
    max-width: 62ch;
}

/* KPI cards */
.stApp .kpi {
    background: var(--surface);
    border: 1px solid var(--line);
    border-radius: 12px;
    padding: 1.1rem 1.25rem;
    height: 100%;
}
.stApp .kpi-label { color: var(--muted) !important; font-size: 0.9rem; font-weight: 500; }
.stApp .kpi-value {
    font-family: 'Bricolage Grotesque', sans-serif;
    color: var(--text) !important;
    font-size: 1.9rem;
    font-weight: 700;
    line-height: 1.2;
    margin-top: 0.2rem;
}
.stApp .kpi-note { color: var(--muted) !important; font-size: 0.82rem; margin-top: 0.15rem; }

/* Prediction result */
.stApp .result {
    background: var(--hero);
    border: 1px solid var(--line);
    border-radius: 16px;
    padding: 1.8rem 2rem;
    margin-top: 1.2rem;
}
.stApp .result-label { color: var(--hero-sub) !important; font-size: 0.95rem; }
.stApp .result-value {
    font-family: 'Bricolage Grotesque', sans-serif;
    color: var(--amber) !important;
    font-size: 3.2rem;
    font-weight: 700;
    line-height: 1.1;
    margin: 0.3rem 0;
}
.stApp .result-note { color: #DCE3EE !important; font-size: 0.95rem; }

/* Insight */
.stApp .insight {
    background: var(--insight-bg);
    border: 1px solid var(--insight-line);
    color: var(--text) !important;
    border-radius: 10px;
    padding: 0.75rem 1rem;
    margin-bottom: 1rem;
}
.stApp .insight b { color: var(--text) !important; }

/* Tables */
.stApp .tbl-wrap {
    overflow-x: auto;
    background: var(--surface);
    border: 1px solid var(--line);
    border-radius: 12px;
}
.stApp .tbl { border-collapse: collapse; width: 100%; font-size: 0.9rem; }
.stApp .tbl th {
    text-align: left !important;
    background: var(--surface2);
    color: var(--text) !important;
    padding: 0.55rem 0.85rem;
    font-weight: 600;
    white-space: nowrap;
}
.stApp .tbl td {
    padding: 0.5rem 0.85rem;
    color: var(--text) !important;
    border-top: 1px solid var(--line);
    white-space: nowrap;
}

/* Forms and inputs */
.stApp [data-testid="stForm"] {
    background: var(--surface);
    border: 1px solid var(--line);
    border-radius: 12px;
    padding: 1.5rem;
}
.stApp [data-baseweb="input"],
.stApp [data-baseweb="base-input"],
.stApp [data-baseweb="input"] input {
    background: var(--surface2) !important;
    color: var(--text) !important;
    border-color: var(--line) !important;
}
.stApp [data-testid="stNumberInput"] button {
    background: var(--surface2) !important;
    color: var(--text) !important;
}
.stApp .stFormSubmitButton button {
    background: var(--amber);
    border: none;
    border-radius: 10px;
    padding: 0.6rem 1.6rem;
}
.stApp .stFormSubmitButton button p { color: #14213D !important; font-weight: 700; }
.stApp .stFormSubmitButton button:hover { background: var(--btn-hover); }
.stApp [data-testid="stAlert"] {
    background: var(--surface);
    border: 1px solid var(--line);
    border-radius: 12px;
}

/* Tabs */
.stApp button[data-baseweb="tab"] p { color: var(--muted) !important; font-weight: 600; }
.stApp button[data-baseweb="tab"][aria-selected="true"] p { color: var(--text) !important; }
.stApp [data-baseweb="tab-highlight"] { background: var(--amber) !important; }
.stApp [data-baseweb="tab-border"] { background: var(--line) !important; }

/* Footer */
.stApp .footer {
    text-align: center;
    color: var(--muted) !important;
    font-size: 0.85rem;
    padding: 0.5rem 0 1rem 0;
}
"""

FONT_IMPORT = (
    "@import url('https://fonts.googleapis.com/css2?"
    "family=Bricolage+Grotesque:opsz,wght@12..96,600;12..96,700"
    "&family=DM+Sans:wght@400;500;600;700&display=swap');"
)

st.markdown(
    f"<style>{FONT_IMPORT}{THEME_VARS}{STATIC_CSS}</style>",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# HELPER FUNCTIONS
# ---------------------------------------------------------------------------

def kpi(label: str, value: str, note: str = "") -> str:
    return (
        f'<div class="kpi">'
        f'<div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div>'
        f'<div class="kpi-note">{note}</div>'
        f"</div>"
    )


def hero(title: str, text: str) -> None:
    st.markdown(
        f'<div class="hero"><div class="hero-icon">⚡</div>'
        f"<div><h1>{title}</h1><p>{text}</p></div></div>",
        unsafe_allow_html=True,
    )


def html_table(data: pd.DataFrame) -> None:
    table = data.to_html(index=False, classes="tbl", border=0)
    st.markdown(f'<div class="tbl-wrap">{table}</div>', unsafe_allow_html=True)


def style_chart(chart: alt.Chart) -> alt.Chart:
    return (
        chart.configure_view(strokeWidth=0)
        .configure_axis(
            labelColor=P["muted"],
            titleColor=P["muted"],
            gridColor=P["line"],
            domainColor=P["line"],
            tickColor=P["line"],
            labelFontSize=12,
            titleFontSize=12,
        )
        .configure_title(color=P["text"], fontSize=14, anchor="start")
        .configure_legend(labelColor=P["muted"], labelFontSize=12)
    )


def show(chart: alt.Chart) -> None:
    st.altair_chart(
        style_chart(chart.properties(background="transparent")),
        use_container_width=True,
        theme=None,
    )


def grouped(data: pd.DataFrame, col: str, labels: dict | None = None) -> pd.DataFrame:
    g = data.groupby(col)[TARGET].mean().reset_index(name="kW")
    g["Label"] = g[col].map(labels) if labels else g[col].astype(str)
    g["Peak"] = g["kW"] == g["kW"].max()
    return g


def bar_chart(g: pd.DataFrame, xtitle: str) -> alt.Chart:
    return (
        alt.Chart(g)
        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
        .encode(
            x=alt.X(
                "Label:N",
                sort=g["Label"].tolist(),
                title=xtitle,
                axis=alt.Axis(labelAngle=0),
            ),
            y=alt.Y("kW:Q", title="Average power (kW)"),
            color=alt.condition(
                alt.datum.Peak, alt.value(P["amber"]), alt.value(P["teal"])
            ),
            tooltip=[
                alt.Tooltip("Label:N", title=xtitle),
                alt.Tooltip("kW:Q", title="Average kW", format=".3f"),
            ],
        )
        .properties(height=320)
    )


def metric_chart(results: pd.DataFrame, metric: str, higher_is_better: bool) -> alt.Chart:
    best = results[metric].max() if higher_is_better else results[metric].min()
    d = results[["Model", metric]].copy()
    d["Best"] = d[metric] == best
    note = "higher is better" if higher_is_better else "lower is better"

    return (
        alt.Chart(d, title=f"{metric} ({note})")
        .mark_bar(cornerRadiusEnd=4)
        .encode(
            x=alt.X(f"{metric}:Q", title=None),
            y=alt.Y(
                "Model:N",
                sort="-x" if higher_is_better else "x",
                title=None,
            ),
            color=alt.condition(
                alt.datum.Best, alt.value(P["amber"]), alt.value(P["teal"])
            ),
            tooltip=["Model:N", alt.Tooltip(f"{metric}:Q", format=".4f")],
        )
        .properties(height=160)
    )


# ---------------------------------------------------------------------------
# DATA LOADING
# ---------------------------------------------------------------------------

@st.cache_data
def load_data() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH, parse_dates=["Datetime"])


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def daily_average(data: pd.DataFrame) -> pd.DataFrame:
    s = data.set_index("Datetime")[TARGET].resample("D").mean().dropna()
    return s.reset_index(name="kW")


@st.cache_data
def load_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


try:
    df = load_data()
    model = load_model()
except Exception as e:
    st.error(
        f"Could not load the dataset or model: {e}. "
        "Check that data/processed/energy_features.csv "
        "and models/energy_model.pkl exist."
    )
    st.stop()

avg_power = df[TARGET].mean()


# ---------------------------------------------------------------------------
# TOP BAR, NAVIGATION AND THEME SWITCH
# ---------------------------------------------------------------------------

st.markdown(
    """
    <div class="topbar">
        <div>
            <div class="brand">⚡ EnergyWise AI</div>
            <div class="brand-sub">Smart household electricity analysis</div>
        </div>
        <div class="chip">Day 26 of 30</div>
    </div>
    """,
    unsafe_allow_html=True,
)

nav_col, mode_col = st.columns([3.4, 1.1], gap="medium")

with nav_col:
    page = st.radio(
        "Navigation",
        PAGES,
        horizontal=True,
        label_visibility="collapsed",
        key="main_navigation",
    )

with mode_col:
    st.radio(
        "Theme",
        ["Light", "Dark"],
        horizontal=True,
        label_visibility="collapsed",
        key="theme_mode",
    )


# ---------------------------------------------------------------------------
# PAGE 1: OVERVIEW
# ---------------------------------------------------------------------------

if page == "Overview":

    hero(
        "Your home's energy at a glance",
        "Total usage, daily trends and the highest readings in the dataset.",
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.markdown(kpi("Total records", f"{len(df):,}"), unsafe_allow_html=True)
    c2.markdown(
        kpi("Average consumption", f"{avg_power:.3f} kW"), unsafe_allow_html=True
    )
    c3.markdown(
        kpi("Maximum consumption", f"{df[TARGET].max():.3f} kW"),
        unsafe_allow_html=True,
    )
    c4.markdown(
        kpi(
            "Date range",
            f"{df['Datetime'].min():%Y} to {df['Datetime'].max():%Y}",
            f"{df['Datetime'].min():%d %b %Y} to {df['Datetime'].max():%d %b %Y}",
        ),
        unsafe_allow_html=True,
    )

    st.markdown("&nbsp;", unsafe_allow_html=True)
    st.subheader("Daily average consumption")
    st.caption("Drag to pan and scroll to zoom.")

    daily = daily_average(df)

    line = (
        alt.Chart(daily)
        .mark_area(
            line={"color": P["teal"], "strokeWidth": 1.5},
            color=P["teal"],
            opacity=0.18,
        )
        .encode(
            x=alt.X("Datetime:T", title=None),
            y=alt.Y("kW:Q", title="Average power (kW)"),
            tooltip=[
                alt.Tooltip("Datetime:T", title="Date", format="%d %b %Y"),
                alt.Tooltip("kW:Q", title="Average kW", format=".3f"),
            ],
        )
        .properties(height=340)
        .interactive(bind_y=False)
    )

    show(line)

    st.subheader("Dataset preview")
    html_table(df.head(10).round(4))


# ---------------------------------------------------------------------------
# PAGE 2: CONSUMPTION ANALYSIS
# ---------------------------------------------------------------------------

elif page == "Consumption Analysis":

    hero(
        "When the house uses the most power",
        "Compare average usage by hour, month and weekday.",
    )

    hourly = grouped(df, "Hour", {h: f"{h:02d}:00" for h in range(24)})
    monthly = grouped(df, "Month", MONTHS)
    weekly = grouped(df, "DayOfWeek", DAYS)

    peak_hour = hourly.loc[hourly["kW"].idxmax(), "Label"]
    peak_month = monthly.loc[monthly["kW"].idxmax(), "Label"]
    peak_day = weekly.loc[weekly["kW"].idxmax(), "Label"]

    st.markdown(
        f'<div class="insight">Usage peaks around <b>{peak_hour}</b>, '
        f"in <b>{peak_month}</b>, and on <b>{peak_day}</b>. "
        "Peak bars are highlighted in amber.</div>",
        unsafe_allow_html=True,
    )

    tab_hour, tab_month, tab_week = st.tabs(["By hour", "By month", "By weekday"])

    with tab_hour:
        show(bar_chart(hourly, "Hour of day"))
    with tab_month:
        show(bar_chart(monthly, "Month"))
    with tab_week:
        show(bar_chart(weekly, "Day of week"))


# ---------------------------------------------------------------------------
# PAGE 3: PREDICTION
# ---------------------------------------------------------------------------

elif page == "Prediction":

    hero(
        "Forecast the next reading",
        "Enter the meter readings and a date. The model estimates the next measurement.",
    )

    st.caption(
        "Calendar features such as day of week and day of year are filled in "
        "automatically from the date you pick."
    )

    with st.form("prediction_form"):

        left, right = st.columns(2, gap="large")

        with left:
            st.subheader("Meter readings")
            active = st.number_input("Global active power (kW)", min_value=0.0, value=1.0)
            reactive = st.number_input("Global reactive power (kVAR)", min_value=0.0, value=0.1)
            voltage = st.number_input("Voltage (V)", min_value=0.0, value=240.0)
            intensity = st.number_input("Global intensity (A)", min_value=0.0, value=4.0)

        with right:
            st.subheader("Sub-metering and time")

            s1, s2, s3 = st.columns(3)
            sub1 = s1.number_input("Kitchen (sub 1)", min_value=0.0, value=0.0)
            sub2 = s2.number_input("Laundry (sub 2)", min_value=0.0, value=0.0)
            sub3 = s3.number_input("Heating (sub 3)", min_value=0.0, value=0.0)

            d_col, t_col = st.columns(2)
            chosen_date = d_col.date_input(
                "Date",
                value=date(2009, 6, 15),
                min_value=date(2006, 1, 1),
                max_value=date(2010, 12, 31),
            )
            chosen_time = t_col.time_input("Time", value=time(12, 0), step=60)

        submitted = st.form_submit_button("⚡ Predict consumption")

    if submitted:

        ts = pd.Timestamp(datetime.combine(chosen_date, chosen_time))

        input_data = pd.DataFrame([{
            "Global_active_power": active,
            "Global_reactive_power": reactive,
            "Voltage": voltage,
            "Global_intensity": intensity,
            "Sub_metering_1": sub1,
            "Sub_metering_2": sub2,
            "Sub_metering_3": sub3,
            "Year": ts.year,
            "Month": ts.month,
            "Day": ts.day,
            "Hour": ts.hour,
            "Minute": ts.minute,
            "DayOfWeek": ts.dayofweek,
            "DayOfYear": ts.dayofyear,
            "IsWeekend": int(ts.dayofweek >= 5),
        }])

        try:
            prediction = float(model.predict(input_data)[0])
            diff = (prediction - avg_power) / avg_power * 100
            direction = "above" if diff >= 0 else "below"

            st.markdown(
                f'<div class="result">'
                f'<div class="result-label">Predicted next consumption</div>'
                f'<div class="result-value">{prediction:.4f} kW</div>'
                f'<div class="result-note">{abs(diff):.0f}% {direction} the dataset '
                f"average of {avg_power:.3f} kW, for {ts:%A, %d %b %Y at %H:%M}."
                f"</div></div>",
                unsafe_allow_html=True,
            )

            st.caption(
                "Experimental prediction based on historical French household "
                "electricity data (2006 to 2010)."
            )

        except Exception as e:
            st.error(f"Prediction failed: {e}")


# ---------------------------------------------------------------------------
# PAGE 4: MODEL PERFORMANCE
# ---------------------------------------------------------------------------

elif page == "Model Performance":

    hero(
        "How well the model performs",
        "Compare models and see predictions against the actual readings.",
    )

    try:
        results = load_csv(RESULTS_PATH)
        predictions = load_csv(PREDICTIONS_PATH)
    except FileNotFoundError as e:
        st.error(
            f"Missing evaluation file: {e.filename}. "
            "Run src/evaluate.py to create it."
        )
        st.stop()

    best = results.loc[results["RMSE"].idxmin()]

    c1, c2, c3, c4 = st.columns(4)

    c1.markdown(kpi("Best model", str(best["Model"]), "Lowest RMSE"), unsafe_allow_html=True)
    c2.markdown(kpi("MAE", f"{best['MAE']:.4f}"), unsafe_allow_html=True)
    c3.markdown(kpi("RMSE", f"{best['RMSE']:.4f}"), unsafe_allow_html=True)
    c4.markdown(kpi("R²", f"{best['R2']:.4f}"), unsafe_allow_html=True)

    st.markdown("&nbsp;", unsafe_allow_html=True)
    st.subheader("Model comparison")
    html_table(results.round(4))

    st.markdown("&nbsp;", unsafe_allow_html=True)

    m1, m2, m3 = st.columns(3)

    with m1:
        show(metric_chart(results, "MAE", higher_is_better=False))
    with m2:
        show(metric_chart(results, "RMSE", higher_is_better=False))
    with m3:
        show(metric_chart(results, "R2", higher_is_better=True))

    st.subheader("Actual vs predicted")
    st.caption("First 300 test samples. The dashed line is the baseline.")

    sample = (
        predictions.head(300)[["Actual", "Predicted", "Baseline"]]
        .reset_index()
        .rename(columns={"index": "Sample"})
        .melt("Sample", var_name="Series", value_name="kW")
    )

    compare = (
        alt.Chart(sample)
        .mark_line(strokeWidth=1.6)
        .encode(
            x=alt.X("Sample:Q", title="Test sample"),
            y=alt.Y("kW:Q", title="Power (kW)"),
            color=alt.Color(
                "Series:N",
                scale=alt.Scale(
                    domain=["Actual", "Predicted", "Baseline"],
                    range=[P["actual"], P["amber"], P["baseline"]],
                ),
                legend=alt.Legend(orient="top", title=None),
            ),
            strokeDash=alt.condition(
                alt.datum.Series == "Baseline",
                alt.value([4, 3]),
                alt.value([1, 0]),
            ),
            tooltip=["Series:N", "Sample:Q", alt.Tooltip("kW:Q", format=".3f")],
        )
        .properties(height=340)
    )

    show(compare)

    if ERRORS_PLOT.exists():
        st.subheader("Prediction errors")
        st.image(str(ERRORS_PLOT), use_container_width=True)


# ---------------------------------------------------------------------------
# FOOTER
# ---------------------------------------------------------------------------

st.markdown("---")

st.markdown(
    '<div class="footer">⚡ EnergyWise AI | Built with Python, Scikit-learn '
    "and Streamlit | Day 26 of 30 Days of AI/ML Projects</div>",
    unsafe_allow_html=True,
)