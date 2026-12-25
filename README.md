# EduPredict
### An Explainable Statistical Learning Framework for Early Student Withdrawal Prediction

<p align="center">
  <strong>Predicting student withdrawal using early academic engagement and machine learning.</strong>
</p>

<p align="center">
  <a href="https://edupredict-pr.streamlit.app/">Live Dashboard</a> •
  <a href="https://github.com/RubabShahzadi/EduPredict">GitHub Repository</a>
</p>

---

## Overview

**EduPredict** is a machine learning and educational analytics project designed to identify students who may be at risk of withdrawing from their courses using information available during the first 30 days of a course.

The project applies statistical learning and tree-based machine learning techniques to early academic engagement, assessment performance, and student demographic information.

Its primary objective is to explore how early learning analytics can support timely identification of potentially at-risk students and inform data-driven educational interventions.

**Explore the live application:**  
https://edupredict-pr.streamlit.app/

## Research Objectives

- Develop an early-warning framework for student withdrawal prediction.
- Identify patterns in student engagement and assessment activity.
- Compare statistical and machine learning classification models.
- Examine predictive feature importance to understand model behavior.
- Provide an interactive dashboard for exploring model performance and individual predictions.

## Dataset

This project uses the **Open University Learning Analytics Dataset (OULAD)**.

OULAD contains anonymized information about students, courses, assessments, and virtual learning environment (VLE) interactions.

**Dataset source:**  
https://analyse.kmi.open.ac.uk/open_dataset

The project uses student registration, demographic, assessment, and VLE interaction records to construct an early prediction dataset.

## Prediction Framework

EduPredict follows a Day-30 prediction approach.

Only information available within the first 30 days of a course is used to construct the early engagement and assessment predictors.

### Target Variable

`withdrawal_target`

- `1` — Student withdrew.
- `0` — Student did not withdraw.

### Data Processing and Feature Engineering

The processed modeling dataset contains:

- **27,356 enrollment records**
- **25 predictive features**
- Student-level group-based train-test splitting
- Early academic engagement and assessment indicators

The engineered features cover three major categories:

| Category | Examples |
|---|---|
| Student demographics | Gender, age band, region, education level |
| Learning engagement | Total clicks, active days, unique VLE sites, early activity, recent activity |
| Assessment performance | Assessments due, submissions, average score, submission rate |

Missing-value indicators are also incorporated to preserve potentially useful information about incomplete student records.

### Data Leakage Prevention

Several precautions were applied:

- Withdrawal information was excluded from the predictor variables.
- Final course outcomes were not used as model inputs.
- Information occurring after the Day-30 prediction window was excluded from early activity predictors.
- Student identifiers were used for grouping, not as predictive features.
- Group-based splitting was used to prevent the same student from appearing in both training and testing sets.

The final split contains 21,884 training records and 5,472 testing records, with zero student overlap.

## Machine Learning Models

Three classification algorithms were developed and evaluated:

1. **Logistic Regression** — Statistical baseline model.
2. **Random Forest** — Ensemble learning model.
3. **XGBoost** — Gradient-boosted decision tree model.

### Model Performance

The following results were obtained on the exploratory holdout test set.

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 66.89% | 30.00% | **62.39%** | 40.51% | 69.56% |
| Random Forest | **76.59%** | **37.35%** | 43.58% | 40.22% | 70.76% |
| XGBoost | 70.87% | 32.13% | 55.01% | **40.57%** | **70.85%** |

### Performance Interpretation

- Random Forest achieved the highest overall accuracy and precision.
- Logistic Regression achieved the highest recall.
- XGBoost achieved the highest F1-score and ROC-AUC.

XGBoost demonstrated the strongest overall balance according to F1-score and ROC-AUC, although the differences between models were relatively small.

Because identifying potentially withdrawing students is important in an early-warning setting, recall and precision should be considered alongside accuracy.

## Model Interpretability

EduPredict includes a feature-importance analysis based on the trained XGBoost model.

Some of the prominent predictive features include:

- Assessment submission rate
- Missing average assessment score indicator
- Course module
- Average assessment score
- Number of assessments due
- Student disability indicator
- Previous academic attempts and studied credits

Feature importance indicates how much a feature contributes to model predictions. It does **not** establish causation or prove that changing a feature will change student withdrawal outcomes.

## Interactive Dashboard

The application is built with Streamlit and provides four main sections.

### 1. Overview
Provides an introduction to the project and an overview of the prediction framework.

### 2. Model Comparison
Compares Logistic Regression, Random Forest, and XGBoost using multiple classification metrics.

### 3. Feature Importance
Explores the predictive importance of features used by the XGBoost model.

### 4. Withdrawal Prediction
Allows users to enter student information, early learning activity, and assessment performance to generate a model-based withdrawal prediction.

**Live Application:**  
https://edupredict-pr.streamlit.app/

## Technology Stack

| Area | Technologies |
|---|---|
| Programming | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn, XGBoost |
| Visualization | Plotly, Matplotlib |
| Dashboard | Streamlit |
| Model Persistence | Joblib |
| Version Control | Git, GitHub |

## Project Structure

```text
EduPredict/
│
├── app/
│   └── dashboard.py
│
├── data/
│   └── processed/
│
├── reports/
│   ├── baseline_metrics.csv
│   ├── tree_model_metrics.csv
│   ├── model_comparison.csv
│   ├── xgboost_feature_importance.csv
│   └── feature_importance.png
│
├── src/
│   ├── build_day30_dataset.py
│   ├── prepare_features.py
│   ├── train_baseline.py
│   ├── train_tree_models.py
│   ├── compare_models.py
│   └── feature_importance.py
│
├── .gitignore
├── requirements.txt
└── README.md
```

## Installation and Local Setup

### Prerequisites

- Python 3.12
- Git
- Required project dependencies

### 1. Clone the repository

```bash
git clone https://github.com/RubabShahzadi/EduPredict.git
cd EduPredict
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate the environment

**Windows:**

```bash
.venv\Scripts\activate
```

**macOS / Linux:**

```bash
source .venv/bin/activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the dashboard

```bash
streamlit run app/dashboard.py
```

The application will be available locally at:

```text
http://localhost:8501
```

**Note:** Raw OULAD files are not included in the repository. Download the dataset from its official source and place the required files in the appropriate local data directory if you intend to reproduce the complete data preparation and training pipeline.

## Research Limitations

This project is an exploratory educational analytics framework and has several limitations:

- Model performance is based on one dataset and an exploratory holdout evaluation.
- The test set was reused during model comparison; therefore, the reported results should not be interpreted as a final independent benchmark.
- Predictive performance may vary across institutions, courses, and student populations.
- Feature importance describes predictive associations rather than causal relationships.
- A model prediction should not be treated as a definitive judgment about an individual student.

The system is intended for research and educational exploration, not automated high-stakes academic decisions.

## Future Work

Potential extensions include:

- Temporal validation across different academic presentations.
- Probability calibration and decision-threshold optimization.
- Further evaluation of recall and precision under different intervention scenarios.
- SHAP-based model explanations.
- Fairness and subgroup performance evaluation.
- Integration with additional learning analytics sources.
- Evaluation on datasets from other educational institutions.

## Author

**Rubab Shahzadi**  
Computer Science Graduate | Software Developer | AI & Machine Learning Research Enthusiast

- GitHub: https://github.com/RubabShahzadi
- Project: https://github.com/RubabShahzadi/EduPredict
- Live Dashboard: https://edupredict-pr.streamlit.app/

## Dataset Acknowledgment

This project uses the Open University Learning Analytics Dataset (OULAD).

Kuzilek, J., Hlosta, M., & Zdrahal, Z. (2017).  
*Open University Learning Analytics dataset.* Scientific Data, 4, 170171.

https://doi.org/10.1038/sdata.2017.171

---

<p align="center">
  <strong>EduPredict — Turning Early Learning Analytics into Predictive Insights.</strong>
</p>
