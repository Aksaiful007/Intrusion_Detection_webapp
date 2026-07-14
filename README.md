# Network Intrusion Detection Web App

A Streamlit demonstration for the CIC-IDS2017 binary intrusion-detection model developed in `final-ids-30ksample-cic2017.ipynb`.
# The app is deployed here....
https://intrusiondetectionwebapp.streamlit.app/

You can check this intrusion detection webapp...
## What it does

- Classifies CICFlowMeter-style network-flow rows as **Benign** or **Attack**.
- Shows the attack probability for every row.
- Lets users download the results as a CSV file.

It is an educational/demo application. It does **not** capture traffic, parse PCAP files, or replace a production IDS.

## Local setup

Use Python 3.10-3.12.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python train_model.py
streamlit run app.py
```

Open the local URL printed by Streamlit, normally `http://localhost:8501`.

## Input CSV

The app requires the 78 numerical CICFlowMeter feature columns used during training. Column names may have leading or trailing spaces; the app removes them. `Label` and `source_file` are optional and ignored. The app cannot directly use `.pcap` files.

## Free deployment: Streamlit Community Cloud

1. Create a new **public** GitHub repository.
2. Copy this project into it, including `app.py`, `model.joblib`, `feature_columns.json`, `training_metrics.json`, `sample_input.csv`, `requirements.txt`, `.python-version`, and `.streamlit/config.toml`.
3. Do not upload the raw CIC-IDS CSV files. They are excluded by `.gitignore`.
4. Create a Streamlit Community Cloud account with GitHub.
5. Choose **Create app**, select the repository, branch, and `app.py`, then click **Deploy**.

The public app will receive a `https://<name>.streamlit.app` URL. Free hosting is suitable for a small demo and portfolio project, not a high-availability production security service.

## Re-training

`train_model.py` uses `friday_data/friday_sample_30k.csv`, applies the notebook's binary label mapping (`BENIGN` vs. all other labels), trains an XGBoost pipeline, evaluates it on a stratified held-out split, then refits and exports the final pipeline.
