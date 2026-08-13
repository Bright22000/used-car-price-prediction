# Used Car Price Prediction

This repository contains a Streamlit app and training scripts for estimating used car prices using feature engineering and target encoding.

## Notes
- Pickle artifacts (`*.pkl`) are excluded from the repo. The app will download required artifacts at startup if missing.

## Run locally
1. Create a Python environment and install dependencies:

```bash
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

2. Run the app:

```bash
streamlit run app.py
```