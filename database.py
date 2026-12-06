import sqlite3
from pathlib import Path
from datetime import datetime, timezone

DB_PATH = Path("data/dermaaware.db")


def get_connection():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row
    return connection


def init_db():
    with get_connection() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS health_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                profile_id TEXT NOT NULL,
                note TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS analyses (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                profile_id TEXT NOT NULL,
                predicted_class TEXT NOT NULL,
                confidence REAL NOT NULL,
                created_at TEXT NOT NULL
            )
        """)
        conn.commit()


def _now():
    return datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M")


def add_health_history(profile_id, note):
    if not profile_id.strip() or not note.strip():
        raise ValueError("Profile ID and note are required.")
    with get_connection() as conn:
        conn.execute(
            "INSERT INTO health_history (profile_id, note, created_at) VALUES (?, ?, ?)",
            (profile_id.strip(), note.strip(), _now()),
        )
        conn.commit()


def get_health_history(profile_id, limit=50):
    with get_connection() as conn:
        rows = conn.execute(
            """SELECT note, created_at FROM health_history
               WHERE profile_id = ? ORDER BY id DESC LIMIT ?""",
            (profile_id.strip(), int(limit)),
        ).fetchall()
    return [dict(row) for row in rows]


def add_analysis(profile_id, predicted_class, confidence):
    with get_connection() as conn:
        conn.execute(
            """INSERT INTO analyses
               (profile_id, predicted_class, confidence, created_at)
               VALUES (?, ?, ?, ?)""",
            (profile_id.strip(), predicted_class, float(confidence), _now()),
        )
        conn.commit()


def get_analyses(profile_id, limit=50):
    with get_connection() as conn:
        rows = conn.execute(
            """SELECT predicted_class AS 'Predicted category',
                      ROUND(confidence * 100, 1) AS 'Model confidence (%)',
                      created_at AS 'Date'
               FROM analyses WHERE profile_id = ?
               ORDER BY id DESC LIMIT ?""",
            (profile_id.strip(), int(limit)),
        ).fetchall()
    return [dict(row) for row in rows]


def delete_profile_data(profile_id):
    with get_connection() as conn:
        conn.execute("DELETE FROM health_history WHERE profile_id = ?", (profile_id.strip(),))
        conn.execute("DELETE FROM analyses WHERE profile_id = ?", (profile_id.strip(),))
        conn.commit()
