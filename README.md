# AeroRoster AI
### AI-Assisted Crew Fatigue Prediction and Route-Based Crew Scheduling

AeroRoster AI is an experimental aviation crew scheduling project that combines Machine Learning and Constraint Programming to explore two interconnected challenges: crew fatigue prediction and operationally constrained crew assignment.

The project uses XGBoost to classify crew members as Fit or Unfit based on fatigue-related operational features and explores Google OR-Tools CP-SAT for formulating crew-to-flight scheduling decisions using variables, domains, and constraints.

The objective is to explore how predictive analytics and mathematical optimization can complement each other in aviation crew scheduling.

> **Project status:** Experimental implementation. The fatigue prediction model currently uses synthetic data with self-generated labels. Its evaluation metrics should not be interpreted as validated real-world aviation fatigue detection performance.

---

## Table of Contents

1. [Problem Statement](#1-problem-statement)
2. [Project Objectives](#2-project-objectives)
3. [System Architecture](#3-system-architecture)
4. [Technology Stack](#4-technology-stack)
5. [Machine Learning Pipeline](#5-machine-learning-pipeline)
6. [Dataset and Feature Engineering](#6-dataset-and-feature-engineering)
7. [Model Development: Random Forest to XGBoost](#7-model-development-random-forest-to-xgboost)
8. [Hyperparameter Tuning](#8-hyperparameter-tuning)
9. [Model Evaluation](#9-model-evaluation)
10. [Classification Threshold Analysis](#10-classification-threshold-analysis)
11. [Explainable AI with SHAP](#11-explainable-ai-with-shap)
12. [Crew Scheduling with Google OR-Tools CP-SAT](#12-crew-scheduling-with-google-or-tools-cp-sat)
13. [Engineering Challenges and Decisions](#13-engineering-challenges-and-decisions)
14. [Project Structure](#14-project-structure)
15. [Installation and Execution](#15-installation-and-execution)
16. [Limitations](#16-limitations)
17. [Future Improvements](#17-future-improvements)
18. [Key Learnings](#18-key-learnings)

---

## 1. Problem Statement

Crew scheduling in aviation involves more than assigning available pilots to flights.

A valid schedule must account for several operational factors:

- Crew availability.
- Pilot qualifications and designated roles.
- Flight assignments and overlapping duties.
- Flight-hour restrictions.
- Required rest periods.
- Fatigue-related operational considerations.

Traditional assignment logic alone does not capture all these considerations.

AeroRoster AI explores the problem through two complementary components:

**Component 1: Fatigue Prediction**

Can a machine learning model identify patterns associated with Fit and Unfit crew classifications using operational and fatigue-related features?

**Component 2: Crew Scheduling Optimization**

Can crew-to-flight assignments be formulated as a constraint satisfaction problem in which every assignment respects defined operational requirements?

The broader idea is to connect predictive analytics with optimization rather than treating fatigue prediction and crew scheduling as completely separate problems.

## 2. Project Objectives

The main objectives are:

1. Develop a machine learning pipeline for experimental crew fatigue classification.
2. Compare tree-based learning approaches, beginning with Random Forest and progressing to XGBoost.
3. Apply hyperparameter tuning and cross-validation.
4. Evaluate classification performance using precision, recall, F1-score, and a confusion matrix.
5. Investigate classification threshold selection.
6. Apply SHAP to understand model feature contributions.
7. Explore mathematical crew assignment using Google OR-Tools CP-SAT.
8. Represent scheduling decisions through decision variables, domains, and operational constraints.
9. Investigate how fatigue-related predictions could eventually inform scheduling decisions.

## 3. System Architecture

AeroRoster AI is organized around two primary processing components.

### A. Machine Learning Engine

The ML pipeline processes crew-related data and produces Fit/Unfit classifications.

Workflow:

1. Load the crew dataset.
2. Prepare the input features.
3. Train and tune the classification model.
4. Evaluate predictions on a held-out test set.
5. Compare classification thresholds.
6. Generate SHAP explanations.
7. Save the trained model and experiment outputs.

### B. Crew Scheduling Optimizer

The scheduling component explores crew assignment using Google OR-Tools CP-SAT.

The scheduling problem is represented using:

- Decision variables for crew-to-flight assignments.
- Domains defining the valid values of those variables.
- Constraints enforcing scheduling requirements.

The intended integration is to use fatigue-related information alongside operational restrictions when evaluating crew scheduling decisions.

The current project should be understood as an experimental implementation of these components, not a certified airline crew management system.

## 4. Technology Stack

| Technology | Purpose |
|---|---|
| Python | Primary programming language |
| Pandas | Data manipulation |
| NumPy | Numerical operations and data generation |
| Scikit-learn | Model evaluation, preprocessing, and hyperparameter search |
| Random Forest | Initial classification approach |
| XGBoost | Gradient boosting classification |
| SHAP | Model explainability |
| Google OR-Tools | Constraint Programming and CP-SAT |
| Streamlit | Application interface |
| Matplotlib | Visualization |
| Joblib | Model and object serialization where required |

## 5. Machine Learning Pipeline

The fatigue prediction component follows a supervised binary classification workflow.

The target classes are:

- Fit
- Unfit

The model learns patterns from the selected operational features and predicts the corresponding class.

The experimentation process includes:

- Dataset preparation.
- Feature selection.
- Model training.
- Hyperparameter tuning.
- Cross-validation.
- Test-set evaluation.
- Threshold experimentation.
- Model explainability.

The purpose of this pipeline is not merely to obtain a high accuracy score, but also to investigate model behavior and understand the limitations of the generated data.

## 6. Dataset and Feature Engineering

### Dataset approach

The project uses a synthetic crew fatigue dataset because a suitable real-world aviation fatigue dataset was not available for the initial experimentation.

The dataset was designed around operational and fatigue-related variables.

The Fit/Unfit labels were generated using a fatigue-scoring formula designed during the project.

This enabled controlled experimentation with classification models, but also introduced an important limitation: the model could learn patterns embedded in the label-generation formula itself.

### Features explored

| Feature | Description |
|---|---|
| reported_sleep_quality | Reported quality of crew sleep |
| flight_hours_7_days | Flight hours accumulated over the previous seven days |
| wocl_crossings_7_days | WOCL crossings during the previous seven days |
| consecutive_early_starts | Consecutive early-start duties |
| time_zones_crossed | Time-zone crossings associated with crew travel |

### Feature relevance

Feature engineering requires domain understanding.

For example, India follows a single standard time zone. Domestic flights between Indian cities do not involve crossing time zones.

Therefore, the time-zone feature requires correction or a more realistic international crew-travel scenario before it can be meaningfully used in a domestic-only dataset.

This is an important data-quality consideration identified during model interpretation.

## 7. Model Development: Random Forest to XGBoost

The initial classification approach used Random Forest.

I then moved to XGBoost to explore gradient boosting, hyperparameter tuning, and model explainability.

The transition provided an opportunity to investigate:

- Tree-based ensemble learning.
- Hyperparameter optimization.
- Cross-validation.
- Classification performance.
- Threshold selection.
- SHAP-based explanations.

The final experiment used XGBoost as the selected classification model.

The numerical Random Forest baseline results were not retained in the final experiment output, so no numerical improvement over Random Forest is claimed.

## 8. Hyperparameter Tuning

GridSearchCV was used to evaluate multiple XGBoost configurations.

### Final search configuration

| Parameter | Selected value |
|---|---:|
| learning_rate | 0.1 |
| max_depth | 3 |
| n_estimators | 200 |
| Candidate combinations | 8 |
| Cross-validation folds | 3 |
| Total model fits | 24 |

**Best cross-validation recall: 0.9174**

### Engineering decision: Cross-validation adjustment

The initial plan was to use 5-fold cross-validation.

However, the available system struggled with the computational workload.

To continue experimentation within the available hardware constraints, I reduced the configuration to 3-fold cross-validation.

This allowed the search to complete 24 model fits across eight candidate configurations.

The change was a computational trade-off, not evidence that three folds are inherently better than five.

## 9. Model Evaluation

The final XGBoost model was evaluated on a test set of 400 observations.

### Overall performance

| Metric | Score |
|---|---:|
| Accuracy | 96.50% |
| Precision | 95.61% |
| Recall | 92.37% |
| F1-score | 93.97% |

### Class-wise classification report

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Fit | 0.97 | 0.98 | 0.98 | 282 |
| Unfit | 0.96 | 0.92 | 0.94 | 118 |
| Macro average | 0.96 | 0.95 | 0.96 | 400 |
| Weighted average | 0.96 | 0.96 | 0.96 | 400 |

### Confusion matrix

| Actual / Predicted | Fit | Unfit |
|---|---:|---:|
| Fit | 277 | 5 |
| Unfit | 9 | 109 |

The model correctly classified:

- 277 Fit observations.
- 109 Unfit observations.

It incorrectly classified:

- 5 Fit observations as Unfit.
- 9 Unfit observations as Fit.

The nine missed Unfit classifications are particularly important to examine in a fatigue-related application.

In a real aviation setting, the consequences of incorrectly classifying a fatigued crew member as Fit could be significant. Therefore, high accuracy alone would not be sufficient to establish operational suitability.

**Important:** These metrics describe performance on a held-out test set from the synthetic dataset. They do not establish real-world fatigue prediction accuracy.

## 10. Classification Threshold Analysis

Instead of relying exclusively on the default 0.5 threshold, I experimented with four classification thresholds.

| Threshold | Precision | Recall | F1-score |
|---|---:|---:|---:|
| 0.3 | 0.8647 | 0.9746 | 0.9163 |
| 0.4 | 0.9174 | 0.9407 | 0.9289 |
| 0.5 | 0.9561 | 0.9237 | 0.9397 |
| 0.6 | 0.9720 | 0.8814 | 0.9244 |

### Observations

- At 0.3, recall reached 97.46%, while precision decreased to 86.47%.
- At 0.4, recall was 94.07% and precision was 91.74%.
- At 0.5, the highest F1-score of 93.97% was obtained.
- At 0.6, precision reached 97.20%, but recall decreased to 88.14%.

This experiment demonstrated how classification thresholds influence the balance between false positives and false negatives.

For a safety-sensitive application, threshold selection would require independent validation and a safety-oriented decision framework rather than relying only on the highest F1-score.

## 11. Explainable AI with SHAP

A high-performing classification model is not automatically an interpretable model.

To investigate which features influenced the XGBoost predictions, I integrated SHAP.

The final experiment used a permutation-based SHAP explainer.

### Mean absolute SHAP feature importance

| Feature | Mean absolute SHAP |
|---|---:|
| reported_sleep_quality | 0.192662 |
| flight_hours_7_days | 0.179880 |
| wocl_crossings_7_days | 0.111048 |
| consecutive_early_starts | 0.109568 |
| time_zones_crossed | 0.046764 |

### Key observations

Reported sleep quality had the highest mean absolute SHAP value, followed by flight hours accumulated over the previous seven days.

These values indicate how strongly the features contributed to model predictions across the explained observations.

SHAP importance does not establish causality or prove that the model has learned scientifically validated fatigue relationships.

The feature importance values also belong to the earlier synthetic-data experiment and should be recalculated after feature corrections.

### Generated experiment outputs

- `shap_summary.png`
- `shap_bar.png`
- `shap_values.csv`
- `shap_feature_importance.csv`

## 12. Crew Scheduling with Google OR-Tools CP-SAT

The optimization component explores crew scheduling using Constraint Programming.

Instead of assigning crew members through arbitrary rules, the problem is formulated through decision variables, domains, and constraints.

### A. Decision Variables

Variables represent the decisions made by the optimizer.

For example:

Let:

`x[c, f]`

represent whether crew member `c` is assigned to flight `f`.

A binary variable can take the values:

- 1: Crew member is assigned.
- 0: Crew member is not assigned.

### B. Domains

A domain defines the valid values a decision variable can take.

For binary assignment variables:

`x[c, f] ∈ {0, 1}`

This restricts the possible assignment decisions.

### C. Constraints

Constraints define the conditions that a valid schedule must satisfy.

The project explores scheduling requirements such as:

| Constraint | Scheduling requirement |
|---|---|
| Captain assignment | Exactly one Captain per flight |
| First Officer assignment | Exactly one First Officer per flight |
| Availability | Only available crew members can be assigned |
| Qualification | Assigned crew must meet flight requirements |
| Flight overlap | Crew cannot be assigned to conflicting flights |
| Flight-hour limits | Respect configured flight-hour restrictions |
| Rest requirements | Account for required rest between duties |

One configured operational assumption considered in the project is a maximum of 35 flight hours in any rolling seven-day period.

This should be treated as a project-specific scheduling assumption pending verification against the applicable current regulations and their exact definitions.

### Hard and soft constraints

An important distinction in constraint programming is the difference between mandatory requirements and optimization preferences.

**Hard constraints** must be satisfied for a schedule to be considered valid.

Examples:
- Crew availability.
- Required qualifications.
- Required crew composition.
- Conflicting flight assignments.

**Soft constraints** represent preferences that the optimizer attempts to satisfy.

Examples may include:
- Reducing consecutive early starts.
- Balancing crew workload.
- Avoiding unnecessary fatigue exposure.

The purpose of this formulation is to explore how a complex scheduling problem can be translated into a mathematical model that a solver can process.

The scheduling component remains experimental and requires further validation against realistic operational scenarios.

## 13. Engineering Challenges and Decisions

This project involved several engineering decisions beyond model selection.

| Challenge | Decision | Learning |
|---|---|---|
| No suitable real-world fatigue dataset | Generated synthetic data | Dataset design and label quality matter |
| Initial Random Forest approach | Experimented with XGBoost | Model selection requires experimentation |
| Computational limitations | Changed 5-fold to 3-fold CV | Adapt experiments to available hardware |
| Accuracy alone was insufficient | Evaluated precision, recall and confusion matrix | Different errors have different consequences |
| Default threshold was not necessarily ideal | Compared four thresholds | Thresholds influence classification behavior |
| Model predictions needed interpretation | Integrated SHAP | Explainability helps investigate model behavior |
| Questionable feature relevance | Investigated domestic time-zone crossings | Domain knowledge is essential to feature engineering |
| Scheduling required more than prediction | Explored CP-SAT formulation | Optimization and prediction address different problems |

## 14. Project Structure

The current project files are organized around the ML engine, XGBoost training pipeline, scheduling optimizer, application interface, and experiment outputs.

```text
Route-Based-Crew-Scheduler/
│
├── app.py
├── ml_engine.py
├── xgboost_engine.py
├── optimizer.py
│
├── crew_fatigue_data.csv
├── xgb_model.json
│
├── shap_bar.png
├── shap_summary.png
├── shap_values.csv
├── shap_feature_importance.csv
├── threshold_results.csv
│
├── requirements.txt
├── README.md
└── .gitignore
```

File responsibilities:

| File | Responsibility |
|---|---|
| `app.py` | Streamlit application entry point |
| `ml_engine.py` | Machine learning integration |
| `xgboost_engine.py` | XGBoost training, evaluation and explainability workflow |
| `optimizer.py` | Crew scheduling optimization logic |
| `crew_fatigue_data.csv` | Synthetic crew fatigue dataset |
| `xgb_model.json` | Saved XGBoost model |
| `requirements.txt` | Python dependencies |
| `shap_bar.png` | SHAP bar visualization |
| `shap_summary.png` | SHAP summary visualization |
| `shap_values.csv` | Detailed SHAP values |
| `shap_feature_importance.csv` | Feature importance results |
| `threshold_results.csv` | Classification threshold comparison |

## 15. Installation and Execution

### Prerequisites

- Python 3.10 or a compatible version.
- Git.
- pip.
- A compatible environment for the project dependencies.

### Step 1: Clone the repository

```bash
git clone https://github.com/Rishisingh10/Route-Based-Crew-Scheduler.git
```

### Step 2: Navigate to the project

```bash
cd Route-Based-Crew-Scheduler
```

### Step 3: Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\activate
```

### Step 4: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 5: Run the application

```bash
streamlit run app.py
```

The application should open in your browser at the local Streamlit address displayed in the terminal.

Note: The exact execution flow and required files should be kept consistent with the current implementation of `app.py` and `requirements.txt`.

## 16. Limitations

AeroRoster AI is an experimental project. Its current limitations include:

**Synthetic dataset and self-generated labels**

The Fit/Unfit labels were created using a fatigue-scoring formula designed during development. Consequently, the model may learn the formula rather than independently discover real-world fatigue relationships.

**No independent operational validation**

The model has not been validated against real airline crew fatigue assessments or independently collected operational data.

**Feature relevance**

The time-zone feature needs correction for domestic-only Indian operations or a more realistic international travel-history scenario.

**Cross-validation**

The final hyperparameter search used three folds because of hardware limitations.

**Scheduling validation**

The CP-SAT formulation requires further testing with realistic crew, flight, availability, rest, and qualification data.

**Safety**

The current model is not a certified fatigue risk management system and must not be used as the sole basis for crew fitness or flight assignment decisions.

## 17. Future Improvements

The next development milestones include:

1. Improve the realism of synthetic crew and flight data.
2. Correct or remove the time-zone feature for domestic-only operations.
3. Introduce independently validated fatigue labels when suitable data becomes available.
4. Re-run model training and SHAP analysis after feature corrections.
5. Explore more rigorous validation strategies.
6. Develop and test the CP-SAT scheduling formulation against realistic operational scenarios.
7. Integrate fatigue predictions with crew scheduling decisions.
8. Add scheduling feasibility checks and more detailed constraint validation.
9. Improve the Streamlit interface to present predictions and optimization outputs.
10. Add automated tests and improve project documentation.

## 18. Key Learnings

Working on AeroRoster AI helped me explore multiple aspects of applied machine learning and optimization.

**Machine Learning**
- Random Forest and XGBoost.
- Feature engineering.
- GridSearchCV and hyperparameter tuning.
- Cross-validation.
- Classification metrics and threshold selection.
- SHAP-based explainability.

**Optimization**
- Constraint Programming.
- Google OR-Tools CP-SAT.
- Decision variables and domains.
- Hard and soft constraints.
- Operational scheduling requirements.

**Engineering**
- Working within hardware constraints.
- Evaluating model errors instead of relying only on accuracy.
- Investigating feature relevance using domain knowledge.
- Understanding the difference between synthetic-data performance and real-world validation.
- Translating operational requirements into mathematical formulations.

---

## Final Thoughts

AeroRoster AI started as an attempt to explore how machine learning could contribute to aviation crew fatigue prediction and scheduling.

At one point, I considered discarding the project because the dataset was synthetic and its labels were generated by me.

Instead, I continued experimenting.

I moved from Random Forest to XGBoost, worked around computational limitations during cross-validation, experimented with classification thresholds, explored SHAP explainability, and investigated how crew scheduling requirements could be expressed using CP-SAT.

The most important lesson was that engineering is not just about achieving a high score. It is about understanding what produced that score, questioning assumptions, identifying limitations, and making informed decisions about what to improve next.

AeroRoster AI remains an evolving experimental project, with a focus on improving data realism, model reliability, and constraint-based scheduling.

**Built as a learning and engineering exploration of Machine Learning and Constraint Programming in aviation.**
