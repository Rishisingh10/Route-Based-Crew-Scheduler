# ✈️ AeroRoster AI: Intelligent Flight & Crew Scheduler

> An enterprise-grade Operations Research and Explainable AI (XAI) engine designed to optimize airline crew scheduling while enforcing DGCA rules and bio-mathematical fatigue limits.

---

## 📌 Overview

Scheduling commercial flights isn't just a logistics problem—it’s a human safety problem. Standard flight schedulers rely solely on rigid legal hours, often ignoring biological factors like circadian rhythm disruption, consecutive night shifts, and cumulative exhaustion.

**AeroRoster AI** bridges this gap by combining **Operations Research (OR)** with **Machine Learning (ML)**. The system acts through two distinct paradigms:

* **The Lawyer (Constraint Solver):** Enforces strict Indian **DGCA (Directorate General of Civil Aviation) FDTL** laws—ensuring every flight has legal crew coverage without exceeding weekly flight hour caps.
* **The Doctor (Fatigue Predictor):** Uses Machine Learning to evaluate a pilot's biological stress factors (*Window of Circadian Low*, time zones crossed, sleep quality). If the AI predicts high fatigue risk, it proactively grounds the pilot—even if they are legally eligible to fly.

---

## 🎯 Key Features

* **Route-Based Crew Matching:** Filters available crew pools and flights dynamically based on selected departure and arrival bases.
* **DGCA Legal Rule Engine:** Built with Google OR-Tools to enforce hard limits (35 weekly flight hours, exact Captain & First Officer composition, maximum daily sectors).
* **Bio-Mathematical Fatigue Modeling:** Leverages a Random Forest model to calculate a composite "Stress Bucket" score based on circadian disruption metrics.
* **Financial Cost Optimization:** Minimizes operational costs by penalizing out-of-base crew deadheading (repositioning & hotel costs) and soft fatigue risk probabilities.
* **Explainable AI (XAI):** Integrated **SHAP (SHapley Additive exPlanations)** to provide transparent, plain-English explanations for why a specific pilot was grounded by the AI.
* **Interactive Streamlit Dashboard:** A clean, multi-column dashboard with collapsible raw datasets and real-time execution analytics.

---

## 🏗️ System Architecture

```text
       ┌────────────────────────┐
       │   User Inputs (Route)  │
       └───────────┬────────────┘
                   │
       ┌───────────▼────────────┐
       │     ml_engine.py       │ ──► Predicts Fatigue Probabilities &
       └───────────┬────────────┘     Generates SHAP Explanations
                   │
       ┌───────────▼────────────┐
       │     optimizer.py       │ ──► Google OR-Tools CP-SAT Engine
       └───────────┬────────────┘     (Enforces DGCA Rules & Minimizes Cost)
                   │
       ┌───────────▼────────────┐
       │        app.py          │ ──► Streamlit Web Interface
       └────────────────────────┘
