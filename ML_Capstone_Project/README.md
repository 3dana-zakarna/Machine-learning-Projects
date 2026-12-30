# ML Capstone Project — Smart Prediction Platform

## Setup (Python 3.11–3.13 recommended)

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```

The ZIP intentionally excludes the machine-specific `.venv` directory.
The three trained model workflows and datasets are preserved.

## Important
The diamond regression model can produce negative estimates for out-of-distribution inputs. The app flags these as invalid instead of presenting them as prices. This is not a replacement for improving or retraining the model.

Only load model `.pkl` files from trusted sources.
