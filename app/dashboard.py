
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
import plotly.express as px


# ==================================================
# CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
DATA = ROOT / "data" / "processed"

st.set_page_config(
    page_title="EduPredict | Student Analytics",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# ==================================================
# CUSTOM UI / CSS
# ==================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

:root {
    --bg: #0b1020;
    --panel: #121d32;
    --border: #293751;
    --text: #f1f5f9;
    --muted: #94a3b8;
}

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background:
        radial-gradient(ellipse at 10% 0%, rgba(99,102,241,0.13), transparent 35%),
        radial-gradient(ellipse at 90% 10%, rgba(56,189,248,0.08), transparent 30%),
        var(--bg);
    color: var(--text);
}

.block-container {
    max-width: 1500px;
    padding-top: 1.5rem;
    padding-bottom: 2rem;
}

/* Remove sidebar completely */

[data-testid="stSidebar"],
[data-testid="stSidebarCollapsedControl"],
[data-testid="stSidebarNav"] {
    display: none !important;
}

[data-testid="stHeader"] {
    background: transparent;
}

/* Typography */

h1, h2, h3, h4 {
    color: #f8fafc !important;
    font-weight: 700 !important;
}

p, label {
    color: #cbd5e1;
}

/* Branding */

.brand {
    display: flex;
    align-items: center;
    gap: 12px;
    margin-bottom: 18px;
}

.brand-icon {
    width: 46px;
    height: 46px;
    border-radius: 14px;
    background: linear-gradient(135deg, #6366f1, #a78bfa);
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 24px;
    box-shadow: 0 5px 25px rgba(99,102,241,0.25);
}

.brand-name {
    font-size: 25px;
    font-weight: 800;
    color: #f8fafc;
    line-height: 1.1;
}

.brand-caption {
    font-size: 11px;
    color: #94a3b8;
    letter-spacing: 1.5px;
    margin-top: 4px;
}

/* Navigation */

div[role="radiogroup"] {
    display: flex;
    gap: 8px;
    background: #111a2d;
    border: 1px solid #293751;
    border-radius: 13px;
    padding: 7px;
    width: fit-content;
    max-width: 100%;
    flex-wrap: wrap;
}

div[role="radiogroup"] label {
    background: transparent;
    border: 1px solid transparent;
    border-radius: 9px;
    padding: 8px 17px;
    transition: all 0.2s ease;
}

div[role="radiogroup"] label:hover {
    background: #202d47;
    border-color: #475569;
}

div[role="radiogroup"] label:has(input:checked) {
    background: linear-gradient(100deg, #4f46e5, #7c3aed);
    border-color: #818cf8;
    box-shadow: 0 4px 15px rgba(99,102,241,0.22);
}

div[role="radiogroup"] label p {
    color: #e2e8f0 !important;
    font-size: 13px;
    font-weight: 600;
}

div[role="radiogroup"] label > div:first-child {
    display: none;
}

/* Hero */

.hero {
    position: relative;
    overflow: hidden;
    background: linear-gradient(115deg, #19294a 0%, #292052 100%);
    border: 1px solid #394a70;
    padding: 32px;
    border-radius: 20px;
    margin: 20px 0 26px 0;
    box-shadow: 0 12px 35px rgba(0,0,0,0.12);
}

.hero:after {
    content: "";
    position: absolute;
    width: 230px;
    height: 230px;
    border-radius: 50%;
    background: rgba(129,140,248,0.10);
    right: -55px;
    top: -100px;
}

.hero-label {
    color: #a5b4fc;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 2px;
    text-transform: uppercase;
}

.hero h1 {
    font-size: clamp(25px, 3vw, 35px);
    margin: 10px 0;
    line-height: 1.25;
}

.hero p {
    color: #cbd5e1;
    margin: 0;
    font-size: 14px;
    max-width: 850px;
    line-height: 1.7;
}

/* Metric cards */

.metric-card {
    background: linear-gradient(145deg, #17243b, #111a2d);
    border: 1px solid #2c3d5c;
    padding: 21px;
    border-radius: 16px;
    min-height: 130px;
    transition: all 0.2s ease;
}

.metric-card:hover {
    border-color: #818cf8;
    transform: translateY(-3px);
    box-shadow: 0 8px 25px rgba(99,102,241,0.10);
}

.metric-label {
    color: #94a3b8;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 0.4px;
}

.metric-value {
    color: #f8fafc;
    font-size: 29px;
    font-weight: 800;
    margin-top: 13px;
}

.metric-note {
    color: #a5b4fc;
    font-size: 12px;
    margin-top: 5px;
}

/* Sections */

.section-heading {
    font-size: 19px;
    font-weight: 700;
    color: #f1f5f9;
    margin: 28px 0 14px 0;
}

.section-subtitle {
    color: #94a3b8;
    font-size: 12px;
    margin-top: -9px;
    margin-bottom: 16px;
}

/* Information cards */

.info-card {
    background: linear-gradient(145deg, #15223a, #111a2d);
    border: 1px solid #2b3b58;
    padding: 23px;
    border-radius: 16px;
}

.info-card p {
    line-height: 1.85;
    color: #c0ccdd;
    font-size: 14px;
    margin: 0;
}

/* Dataframes */

div[data-testid="stDataFrame"] {
    border: 1px solid #293751;
    border-radius: 12px;
    overflow: hidden;
}

/* Buttons */

.stButton > button,
.stFormSubmitButton > button {
    background: linear-gradient(100deg, #4f46e5, #8b5cf6);
    color: white;
    border: 1px solid #818cf8;
    border-radius: 10px;
    font-weight: 700;
    padding: 11px 20px;
    transition: all 0.2s ease;
}

.stButton > button:hover,
.stFormSubmitButton > button:hover {
    background: linear-gradient(100deg, #6366f1, #a78bfa);
    border-color: #c4b5fd;
    color: white;
    transform: translateY(-2px);
}

/* Inputs */

div[data-baseweb="select"] > div,
div[data-baseweb="input"] > div {
    background: #172238;
    border-color: #34445e;
    border-radius: 9px;
}

input, textarea {
    color: #f8fafc !important;
}

/* Metrics and alerts */

[data-testid="stMetric"] {
    background: #151f35;
    border: 1px solid #293751;
    border-radius: 12px;
    padding: 15px;
}

div[data-testid="stAlert"] {
    border-radius: 12px;
}

/* Footer */

.footer {
    border-top: 1px solid #293751;
    color: #64748b;
    text-align: center;
    font-size: 12px;
    padding: 25px 0 5px 0;
    margin-top: 35px;
}

hr {
    border-color: #293751;
}

/* Responsive */

@media (max-width: 768px) {
    .block-container {
        padding: 1rem;
    }

    .hero {
        padding: 23px;
    }

    div[role="radiogroup"] {
        width: 100%;
    }

    div[role="radiogroup"] label {
        padding: 7px 10px;
    }
}
</style>
""", unsafe_allow_html=True)


# ==================================================
# LOAD DATA
# ==================================================

@st.cache_resource
def load_model():
    return joblib.load(REPORTS / "xgboost.joblib")


@st.cache_data
def load_data():
    return pd.read_csv(DATA / "day30_model_dataset.csv")


@st.cache_data
def load_comparison():
    return pd.read_csv(REPORTS / "model_comparison.csv")


@st.cache_data
def load_importance():
    return pd.read_csv(REPORTS / "xgboost_feature_importance.csv")


model = load_model()
dataset = load_data()
comparison = load_comparison()
importance = load_importance()


# ==================================================
# REUSABLE COMPONENTS
# ==================================================

def hero(title, subtitle, label="EDUPREDICT ANALYTICS"):
    st.markdown(f"""
    <div class="hero">
        <div class="hero-label">{label}</div>
        <h1>{title}</h1>
        <p>{subtitle}</p>
    </div>
    """, unsafe_allow_html=True)


def metric_card(label, value, note):
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">{label}</div>
        <div class="metric-value">{value}</div>
        <div class="metric-note">{note}</div>
    </div>
    """, unsafe_allow_html=True)


def section_title(title, subtitle=None):
    st.markdown(
        f'<div class="section-heading">{title}</div>',
        unsafe_allow_html=True
    )

    if subtitle:
        st.markdown(
            f'<div class="section-subtitle">{subtitle}</div>',
            unsafe_allow_html=True
        )


chart_layout = dict(
    paper_bgcolor="#121d32",
    plot_bgcolor="#121d32",
    font=dict(color="#cbd5e1", family="DM Sans"),
    margin=dict(l=20, r=20, t=45, b=20),
    legend=dict(font=dict(color="#cbd5e1")),
    xaxis=dict(
        gridcolor="#293751",
        zerolinecolor="#293751"
    ),
    yaxis=dict(
        gridcolor="#293751",
        zerolinecolor="#293751"
    ),
    hoverlabel=dict(
        bgcolor="#202d47",
        font_color="#ffffff"
    )
)


# ==================================================
# TOP BRANDING & NAVIGATION
# ==================================================

st.markdown("""
<div class="brand">
    <div class="brand-icon">🎓</div>
    <div>
        <div class="brand-name">EduPredict</div>
        <div class="brand-caption">STUDENT ANALYTICS PLATFORM</div>
    </div>
</div>
""", unsafe_allow_html=True)

section = st.radio(
    "Navigation",
    [
        "Overview",
        "Model Comparison",
        "Feature Importance",
        "Withdrawal Prediction"
    ],
    horizontal=True,
    label_visibility="collapsed"
)

st.markdown("---")


# ==================================================
# OVERVIEW
# ==================================================

if section == "Overview":

    total_records = len(dataset)
    withdrawal_rate = dataset["withdrawal_target"].mean() * 100
    withdrawn = int(dataset["withdrawal_target"].sum())
    retained = total_records - withdrawn

    hero(
        "Early Student Withdrawal Prediction",
        "An explainable statistical learning framework for identifying "
        "student withdrawal risk using information available within "
        "the first 30 days."
    )

    # Metrics

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        metric_card(
            "STUDENT RECORDS",
            f"{total_records:,}",
            "OULAD dataset"
        )

    with c2:
        metric_card(
            "PREDICTORS",
            "25",
            "Selected input features"
        )

    with c3:
        metric_card(
            "WITHDRAWAL RATE",
            f"{withdrawal_rate:.2f}%",
            "Dataset distribution"
        )

    with c4:
        metric_card(
            "SELECTED MODEL",
            "XGBoost",
            "Predictive model"
        )

    # Project objective

    section_title(
        "Project Objective",
        "Understanding student withdrawal through early learning indicators"
    )

    st.markdown("""
    <div class="info-card">
        <p>
        EduPredict analyzes student demographics, assessment performance,
        and early virtual learning environment activity to estimate the
        likelihood of student withdrawal. The framework focuses on
        information available within the first 30 days of a course,
        supporting early identification rather than relying on
        end-of-course information.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # Outcome distribution

    section_title(
        "Student Outcome Distribution",
        "Breakdown of withdrawal and non-withdrawal enrollment records"
    )

    left, right = st.columns([1, 1.5])

    with left:

        outcome_df = pd.DataFrame({
            "Outcome": ["Not Withdrawn", "Withdrawn"],
            "Students": [retained, withdrawn]
        })

        fig = px.pie(
            outcome_df,
            names="Outcome",
            values="Students",
            hole=0.68,
            color="Outcome",
            color_discrete_map={
                "Not Withdrawn": "#6366f1",
                "Withdrawn": "#f59e0b"
            }
        )

        fig.update_layout(
            **chart_layout,
            height=340,
            showlegend=True
        )

        fig.update_traces(
            textinfo="percent",
            textfont_size=14,
            hovertemplate=(
                "<b>%{label}</b><br>"
                "Records: %{value:,}<br>"
                "Share: %{percent}<extra></extra>"
            )
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
            config={"displayModeBar": False}
        )

    with right:

        st.markdown("#### Dataset Snapshot")

        a, b = st.columns(2)

        with a:
            metric_card(
                "NOT WITHDRAWN",
                f"{retained:,}",
                f"{100 - withdrawal_rate:.2f}% of records"
            )

        with b:
            metric_card(
                "WITHDRAWN",
                f"{withdrawn:,}",
                f"{withdrawal_rate:.2f}% of records"
            )

        st.markdown("<br>", unsafe_allow_html=True)

        st.markdown("""
        <div class="info-card">
            <p>
            <b>Dataset:</b> Open University Learning Analytics Dataset
            <br><br>
            <b>Prediction window:</b> First 30 days
            <br><br>
            <b>Learning approach:</b> Statistical and machine learning
            </p>
        </div>
        """, unsafe_allow_html=True)

    # Dataset preview

    section_title(
        "Dataset Preview",
        "A sample of the processed student enrollment records"
    )

    st.dataframe(
        dataset.head(10),
        use_container_width=True,
        hide_index=True
    )


# ==================================================
# MODEL COMPARISON
# ==================================================

elif section == "Model Comparison":

    hero(
        "Model Performance",
        "Compare the predictive performance of Logistic Regression, "
        "Random Forest, and XGBoost.",
        "MODEL EVALUATION"
    )

    section_title(
        "Performance Summary",
        "Evaluation metrics from the exploratory holdout comparison"
    )

    display_df = comparison.copy()

    format_columns = [
        "Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"
    ]

    for col in format_columns:
        if col in display_df.columns:
            display_df[col] = display_df[col].map(
                lambda x: f"{x:.2%}"
            )

    st.dataframe(
        display_df,
        use_container_width=True,
        hide_index=True
    )

    section_title(
        "Interactive Metric Comparison",
        "Select a metric to explore model performance"
    )

    metric = st.selectbox(
        "Choose evaluation metric",
        ["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"]
    )

    fig = px.bar(
        comparison,
        x="Model",
        y=metric,
        color="Model",
        text=metric,
        color_discrete_sequence=[
            "#818cf8",
            "#a78bfa",
            "#38bdf8"
        ],
        title=f"{metric} Across Models",
        hover_data={"Model": True, metric: ":.2%"}
    )

    fig.update_traces(
        texttemplate="%{text:.2%}",
        textposition="outside",
        marker_line_width=0
    )

    # FIXED: Merge yaxis with existing chart layout.
    # This avoids passing yaxis twice to update_layout.

    updated_layout = {
        **chart_layout,
        "yaxis": {
            **chart_layout["yaxis"],
            "title": metric,
            "range": [0, 1.08],
            "tickformat": ".0%"
        }
    }

    fig.update_layout(
        **updated_layout,
        height=430,
        xaxis_title="",
        showlegend=False
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.markdown("""
    <div class="info-card">
        <p>
        <b>Model observation:</b> XGBoost achieved the highest F1-score
        (40.57%) and ROC-AUC (70.85%) among the three evaluated models.
        The differences are relatively small, so these results should
        be interpreted as an exploratory holdout comparison.
        </p>
    </div>
    """, unsafe_allow_html=True)


# ==================================================
# FEATURE IMPORTANCE
# ==================================================

elif section == "Feature Importance":

    hero(
        "Feature Importance",
        "Explore the features contributing most to the XGBoost model's "
        "predictive decisions.",
        "MODEL INTERPRETABILITY"
    )

    section_title(
        "Feature Ranking",
        "Explore how predictive importance is distributed across features"
    )

    top_n = st.slider(
        "Number of features to display",
        min_value=5,
        max_value=min(25, len(importance)),
        value=min(15, len(importance))
    )

    top_features = importance.head(top_n).sort_values(
        "Importance",
        ascending=True
    )

    fig = px.bar(
        top_features,
        x="Importance",
        y="Feature",
        orientation="h",
        color="Importance",
        color_continuous_scale=[
            "#3730a3",
            "#818cf8",
            "#c4b5fd"
        ],
        title=f"Top {top_n} Predictive Features",
        hover_data={"Importance": ":.4f"}
    )

    fig.update_traces(
        marker_line_width=0
    )

    fig.update_layout(
        **chart_layout,
        height=max(420, top_n * 34),
        coloraxis_showscale=False,
        xaxis_title="Importance",
        yaxis_title=""
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    section_title(
        "Feature Importance Data",
        "Numerical importance scores for the selected features"
    )

    st.dataframe(
        importance.head(top_n),
        use_container_width=True,
        hide_index=True
    )

    st.markdown("""
    <div class="info-card">
        <p>
        <b>Interpretation note:</b> Feature importance reflects
        predictive use by the model. It does not establish causal
        relationships or prove that a feature directly causes withdrawal.
        </p>
    </div>
    """, unsafe_allow_html=True)


# ==================================================
# WITHDRAWAL PREDICTION
# ==================================================

elif section == "Withdrawal Prediction":

    hero(
        "Student Risk Assessment",
        "Enter early student information to estimate withdrawal probability.",
        "PREDICTION WORKSPACE"
    )

    st.info(
        "Enter values representing the first 30 days of course activity. "
        "The prediction is an experimental model estimate."
    )

    with st.form("prediction_form"):

        section_title("01 · Student Information")

        col1, col2, col3 = st.columns(3)

        with col1:

            module = st.selectbox(
                "Course Module",
                ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF", "GGG"]
            )

            gender = st.selectbox(
                "Gender",
                ["M", "F"]
            )

            age_band = st.selectbox(
                "Age Band",
                ["0-35", "35-55", "55<="]
            )

        with col2:

            presentation = st.selectbox(
                "Course Presentation",
                ["2013J", "2013B", "2014J", "2014B"]
            )

            education = st.selectbox(
                "Highest Education",
                [
                    "No Formal quals",
                    "Lower Than A Level",
                    "A Level or Equivalent",
                    "HE Qualification",
                    "Post Graduate Qualification"
                ]
            )

            disability = st.selectbox(
                "Disability",
                ["N", "Y"]
            )

        with col3:

            region = st.selectbox(
                "Region",
                sorted(dataset["region"].dropna().unique().tolist())
            )

            credits = st.number_input(
                "Studied Credits",
                min_value=0,
                max_value=300,
                value=60
            )

            attempts = st.number_input(
                "Previous Attempts",
                min_value=0,
                max_value=10,
                value=0
            )

        st.markdown("---")

        section_title("02 · Early Learning Activity")

        col1, col2, col3 = st.columns(3)

        with col1:

            registration = st.number_input(
                "Registration Days",
                min_value=-365,
                max_value=0,
                value=-30
            )

            clicks = st.number_input(
                "Total VLE Clicks",
                min_value=0,
                value=100
            )

        with col2:

            active_days = st.number_input(
                "Active Days",
                min_value=0,
                max_value=30,
                value=10
            )

            unique_sites = st.number_input(
                "Unique VLE Sites",
                min_value=0,
                value=5
            )

        with col3:

            assessments_due = st.number_input(
                "Assessments Due",
                min_value=0,
                value=2
            )

            assessments_submitted = st.number_input(
                "Assessments Submitted",
                min_value=0,
                value=1
            )

        st.markdown("---")

        section_title("03 · Assessment Performance")

        average_score = st.number_input(
            "Average Assessment Score",
            min_value=0.0,
            max_value=100.0,
            value=65.0
        )

        submitted = st.form_submit_button(
            "⚡ Calculate Withdrawal Risk",
            use_container_width=True
        )

    if submitted:

        submission_rate = (
            assessments_submitted / assessments_due
            if assessments_due > 0 else 0.0
        )

        early_activity = clicks * 0.5
        recent_activity = clicks * 0.5

        input_data = pd.DataFrame([{
            "num_of_prev_attempts": attempts,
            "studied_credits": credits,
            "date_registration": registration,
            "total_clicks": clicks,
            "active_days": active_days,
            "unique_sites": unique_sites,
            "early_activity": early_activity,
            "recent_activity": recent_activity,
            "assessments_due": assessments_due,
            "assessments_submitted": assessments_submitted,
            "average_score": average_score,
            "submission_rate": submission_rate,
            "gender": gender,
            "region": region,
            "highest_education": education,
            "imd_band": "Unknown",
            "age_band": age_band,
            "disability": disability,
            "code_module": module,
            "code_presentation": presentation,
            "registration_date_missing": 0,
            "date_registration_missing": 0,
            "average_score_missing": 0,
            "submission_rate_missing": 0,
            "imd_band_missing": 1
        }])

        probability = model.predict_proba(input_data)[0][1]
        prediction = int(probability >= 0.5)

        st.markdown("---")

        section_title(
            "Prediction Result",
            "Estimated probability generated by the trained XGBoost model"
        )

        result_col, detail_col = st.columns([1, 1.5])

        with result_col:

            metric_card(
                "ESTIMATED WITHDRAWAL PROBABILITY",
                f"{probability:.2%}",
                "XGBoost prediction"
            )

        with detail_col:

            if prediction == 1:
                st.warning(
                    "Higher predicted withdrawal risk at the "
                    "default 0.50 classification threshold."
                )
            else:
                st.success(
                    "The model predicts the student will not "
                    "withdraw at the default threshold."
                )

            st.markdown("**Probability Indicator**")

            st.progress(float(probability))

            st.caption(
                "Classification threshold: 0.50"
            )

        st.caption(
            "This is an experimental model estimate, not a confirmed "
            "outcome or a validated intervention decision."
        )


# ==================================================
# FOOTER
# ==================================================

st.markdown("""
<div class="footer">
    <b>EduPredict</b> · Early Student Withdrawal Prediction
    <br>
    Explainable Statistical Learning Framework
</div>
""", unsafe_allow_html=True)
