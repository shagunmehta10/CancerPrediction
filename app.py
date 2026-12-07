"""
Breast Cancer Prediction – educational demo (Flask + scikit-learn + SQLite).

Run locally:  python app.py   ->  http://127.0.0.1:5000
Production :  gunicorn -b 0.0.0.0:$PORT app:app

Environment variables (all optional)
  ADMIN_TOKEN   if set, deleting / clearing history requires this token
  APP_DATA_DIR  where the model and database live (default ./instance)
  PORT          port for `python app.py`
NOT a medical device. Do not use for health decisions.
"""
import os
from functools import wraps

from flask import Flask, Response, jsonify, render_template, request

import db
import ml

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 256 * 1024
ADMIN_TOKEN = os.environ.get("ADMIN_TOKEN", "")

db.init()
model = ml.Model()


def admin_required(fn):
    @wraps(fn)
    def wrapper(*a, **k):
        if ADMIN_TOKEN and request.headers.get("X-Admin-Token", "") != ADMIN_TOKEN:
            return jsonify(ok=False, error="Admin token required."), 401
        return fn(*a, **k)
    return wrapper


# ---------------------------------------------------------------- pages
@app.get("/")
def page_predict():
    return render_template("predict.html", page="predict")


@app.get("/history")
def page_history():
    return render_template("history.html", page="history")


@app.get("/about")
def page_about():
    return render_template("about.html", page="about")


@app.get("/health")
def health():
    return jsonify(ok=True)


# ---------------------------------------------------------------- API
@app.get("/api/schema")
def api_schema():
    groups = []
    for suffix, title in ml.GROUPS:
        fields = []
        for base, label in ml.BASE_FEATURES.items():
            name = f"{base}_{suffix}"
            lo, hi = model.b["ranges"][name]
            fields.append({"name": name, "label": label, "help": ml.FEATURE_HELP[base],
                           "min": lo, "max": hi, "mean": model.b["means"][name]})
        groups.append({"key": suffix, "title": title, "fields": fields})
    return jsonify(ok=True, groups=groups, n_samples=model.n_samples)


@app.get("/api/sample/<int:i>")
def api_sample(i):
    if not 0 <= i < model.n_samples:
        return jsonify(ok=False, error=f"Sample must be between 1 and {model.n_samples}."), 404
    return jsonify(ok=True, features=model.sample(i), sample_no=i + 1)


@app.post("/api/predict")
def api_predict():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify(ok=False, error="Expected a JSON body."), 400
    features = payload.get("features")
    try:
        result = model.predict(features)
    except ValueError as exc:
        return jsonify(ok=False, error=str(exc)), 422

    # A sample counts as "from the dataset" only if the numbers were not edited.
    source, sample_no, truth = "manual", None, None
    idx = payload.get("sample_index")
    if isinstance(idx, int) and 0 <= idx < model.n_samples:
        original = model.sample(idx)
        if all(abs(float(features[k]) - original[k]) < 1e-9 for k in original):
            source, sample_no, truth = "sample", idx + 1, model.sample_truth(idx)

    result["id"] = db.add(source, sample_no, result, truth, {k: float(features[k]) for k in model.features})
    result["source"], result["sample_no"], result["dataset_label"] = source, sample_no, truth
    return jsonify(ok=True, **result)


@app.get("/api/history")
def api_history():
    return jsonify(ok=True, rows=db.history(request.args.get("limit", 200)), stats=db.stats())


@app.get("/api/history.csv")
def api_history_csv():
    return Response(db.to_csv(), mimetype="text/csv",
                    headers={"Content-Disposition": "attachment; filename=prediction_history.csv"})


@app.delete("/api/history/<int:pid>")
@admin_required
def api_history_delete(pid):
    return (jsonify(ok=True) if db.delete(pid) else (jsonify(ok=False, error="Not found."), 404))


@app.delete("/api/history")
@admin_required
def api_history_clear():
    return jsonify(ok=True, deleted=db.clear())


@app.get("/api/model")
def api_model():
    return jsonify(ok=True, **model.info())


@app.errorhandler(404)
def not_found(_):
    if request.path.startswith("/api/"):
        return jsonify(ok=False, error="Not found."), 404
    return render_template("predict.html", page="predict"), 404


@app.errorhandler(413)
def too_large(_):
    return jsonify(ok=False, error="Request too large."), 413


@app.errorhandler(500)
def server_error(_):
    return jsonify(ok=False, error="Unexpected server error."), 500


if __name__ == "__main__":
    m = model.b["metrics"]
    port = int(os.environ.get("PORT", "5000"))
    print(f"\n  Breast Cancer demo ready  (held-out accuracy {m['accuracy'] * 100:.2f}%)  ->  http://127.0.0.1:{port}\n")
    app.run(host="0.0.0.0" if os.environ.get("PORT") else "127.0.0.1", port=port, debug=False)
