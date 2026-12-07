"""SQLite history of predictions."""
import csv
import io
import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone

from ml import DATA_DIR

DB_PATH = os.path.join(DATA_DIR, "cancer.db")
MAX_ROWS = 5000

SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    ts            TEXT NOT NULL,
    source        TEXT NOT NULL CHECK (source IN ('sample', 'manual')),
    sample_no     INTEGER,
    prediction    TEXT NOT NULL,
    p_malignant   REAL NOT NULL,
    uncertain     INTEGER NOT NULL DEFAULT 0,
    dataset_label TEXT,
    features      TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_pred_ts ON predictions (ts);
"""


@contextmanager
def connect():
    os.makedirs(DATA_DIR, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init():
    with connect() as c:
        c.executescript(SCHEMA)


def add(source, sample_no, result, dataset_label, features):
    with connect() as c:
        cur = c.execute(
            "INSERT INTO predictions (ts, source, sample_no, prediction, p_malignant, uncertain, dataset_label, features) "
            "VALUES (?,?,?,?,?,?,?,?)",
            (datetime.now(timezone.utc).isoformat(timespec="seconds"), source, sample_no, result["prediction"],
             result["p_malignant"], int(result["uncertain"]), dataset_label, json.dumps(features)))
        c.execute("DELETE FROM predictions WHERE id <= (SELECT MAX(id) FROM predictions) - ?", (MAX_ROWS,))
        return cur.lastrowid


def history(limit=200):
    with connect() as c:
        rows = [dict(r) for r in c.execute("SELECT * FROM predictions ORDER BY id DESC LIMIT ?", (max(1, min(int(limit), 1000)),))]
    for r in rows:
        r["features"] = json.loads(r["features"])
    return rows


def delete(pid):
    with connect() as c:
        return c.execute("DELETE FROM predictions WHERE id=?", (pid,)).rowcount > 0


def clear():
    with connect() as c:
        return c.execute("DELETE FROM predictions").rowcount


def stats():
    with connect() as c:
        total = c.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
        mal = c.execute("SELECT COUNT(*) FROM predictions WHERE prediction='Malignant'").fetchone()[0]
        unc = c.execute("SELECT COUNT(*) FROM predictions WHERE uncertain=1").fetchone()[0]
        graded = c.execute("SELECT COUNT(*) FROM predictions WHERE dataset_label IS NOT NULL").fetchone()[0]
        right = c.execute("SELECT COUNT(*) FROM predictions WHERE dataset_label IS NOT NULL AND dataset_label=prediction").fetchone()[0]
    return {"total": total, "malignant": mal, "benign": total - mal, "uncertain": unc, "graded": graded, "correct": right}


def to_csv():
    out = io.StringIO()
    w = csv.writer(out)
    w.writerow(["id", "timestamp_utc", "source", "sample_no", "prediction", "p_malignant", "uncertain", "dataset_label"])
    for r in history(MAX_ROWS):
        w.writerow([r["id"], r["ts"], r["source"], r["sample_no"], r["prediction"], r["p_malignant"], r["uncertain"], r["dataset_label"]])
    return out.getvalue()
