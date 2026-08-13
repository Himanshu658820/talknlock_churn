# Talknlock Marketing Intelligence System

This repository contains a prototype AI/ML-powered Marketing Intelligence System for Talknlock.

The prototype focuses on:

- Marketing dataset generation
- Exploratory data analysis
- Client churn prediction
- Model explainability
- Interactive Streamlit prototype
- Production architecture thinking

## Selected ML Problem

This project uses:

**Option C — Client Churn Prediction**

The goal is to predict whether a client is likely to churn based on marketing performance, client satisfaction, reporting delays, ROI, engagement, and support behavior.

## Project Structure

```text
talknlock-marketing-intelligence/
├── data/
│   ├── generate_data.py
│   └── agency_churn_data.csv
├── notebooks/
│   ├── 01_eda_and_analysis.ipynb
│   └── 02_model_training.ipynb
├── app/
│   └── app.py
├── docs/
│   ├── make_architecture_diagram.py
│   └── Architecture_Diagram.png
├── models/
│   ├── churn_pipeline.joblib
│   └── model_meta.json
├── README.md
└── requirements.txt