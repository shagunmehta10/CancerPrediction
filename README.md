# Nucleus Lab – Breast Cancer Prediction (educational demo)

Flask + scikit-learn + SQLite. **Not a medical device.**

## Run (Windows)
Double-click `run_windows.bat`, or:

    python -m venv .venv
    .venv\Scripts\activate
    pip install -r requirements.txt
    python app.py

Open **http://127.0.0.1:5000**. The model trains automatically on first start (~1 s).

## Pages
- **Predict** – load a held-out test sample or enter 30 values; get probability, uncertainty, warnings for out-of-range inputs and the top 5 features that drove the result.
- **History** – every run stored in SQLite (`instance/cancer.db`), CSV export, delete.
- **About the model** – held-out metrics, confusion matrix and limitations (all computed, nothing hard-coded).

## Deploy
    docker build -t nucleus-lab . && docker run -p 8000:8000 -e ADMIN_TOKEN=choose-a-secret -v nl-data:/app/instance nucleus-lab
Works on Render / Railway / Fly with the Dockerfile; mount a volume at `/app/instance` to keep history. `ADMIN_TOKEN` protects deleting history.

## What was fixed vs. the original
| Problem | Fix |
|---|---|
| Two different UIs (inline HTML in `app.py` and an unused `templates/index.html`) with mismatched API routes | One backend, one UI |
| `train_model.py` saved a `.pkl` that `app.py` ignored (it retrained on every start) | Single shared pipeline, saved with joblib, reloaded; auto-retrains if data or scikit-learn version changes |
| Sample patients came from the whole dataset, including training rows → inflated results | Samples only from the 20 % held-out test split |
| Accuracy hard-coded to 96.49 % in the HTML version | Computed (accuracy, sensitivity, specificity, AUC, CV) |
| No input validation (crash on bad/missing values) | Validation, 422 errors, out-of-range warnings |
| No explanation, no uncertainty | Per-feature contributions, 35–65 % "uncertain" band |
| No database | SQLite history with stats and CSV export |
| UTF-8 BOM at the start of files, `render_template_string` | Cleaned |

## Honest note
Test accuracy ≈ 96.5 %, but 3 of 42 malignant test cases were missed (sensitivity ≈ 92.9 %). 114 test cases is a small sample, so these numbers have wide error bars.


## Free deployment (Render + Vercel)

This repository is split into two deployable parts:

- **Frontend (Vercel):** the static HTML/CSS/JavaScript app in `frontend/`. Configure the Vercel project's Root Directory as `frontend`.
- **Backend (Render):** the Flask API at the repository root, built with the included Dockerfile. The Vercel rewrites in `frontend/vercel.json` forward `/api/*` to the Render service.

Live services:
- Frontend: https://cancer-prediction-frontend-eight.vercel.app
- Backend: https://cancerprediction-api.onrender.com
- Backend health: https://cancerprediction-api.onrender.com/health

The Render Free filesystem is ephemeral. Prediction history in SQLite may be lost when the service is replaced or redeployed. Use a persistent database for durable shared history. This application is an educational demonstration only and must not be used for diagnosis or medical decisions.
