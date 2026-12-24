"""SQLite storage for alerts, AI explanations and analyst feedback."""
import json
import sqlite3
from datetime import datetime

import pandas as pd

import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS alerts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    event_time TEXT,
    src_ip TEXT,
    dst_ip TEXT,
    predicted_label TEXT,
    confidence REAL,
    alert_text TEXT,
    technique_id TEXT,
    technique_name TEXT,
    severity TEXT,
    summary TEXT,
    actions TEXT,
    engine TEXT,
    feedback TEXT
);
"""


def connect(path=config.DB_PATH):
    conn = sqlite3.connect(path)
    conn.execute(SCHEMA)
    return conn


def save_alert(row, explanation, conn=None):
    own = conn is None
    conn = conn or connect()
    cur = conn.execute(
        """INSERT INTO alerts (created_at, event_time, src_ip, dst_ip, predicted_label, confidence, alert_text,
           technique_id, technique_name, severity, summary, actions, engine)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (
            datetime.now().isoformat(timespec="seconds"),
            str(row.get("timestamp", "")),
            str(row.get("src_ip", "")),
            str(row.get("dst_ip", "")),
            row.get("predicted_label"),
            float(row.get("confidence", 0) or 0),
            row.get("alert_text"),
            explanation.get("technique_id"),
            explanation.get("technique_name"),
            explanation.get("severity"),
            explanation.get("summary"),
            json.dumps(explanation.get("recommended_actions", [])),
            explanation.get("engine"),
        ),
    )
    conn.commit()
    rowid = cur.lastrowid
    if own:
        conn.close()
    return rowid


def load_alerts(conn=None):
    own = conn is None
    conn = conn or connect()
    df = pd.read_sql_query("SELECT * FROM alerts ORDER BY id DESC", conn)
    if own:
        conn.close()
    return df


def set_feedback(alert_id, feedback, conn=None):
    """feedback: 'correct' or 'incorrect' (analyst review)."""
    own = conn is None
    conn = conn or connect()
    conn.execute("UPDATE alerts SET feedback=? WHERE id=?", (feedback, alert_id))
    conn.commit()
    if own:
        conn.close()
