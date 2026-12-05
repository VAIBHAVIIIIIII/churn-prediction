from contextlib import closing
import json
import os
from pathlib import Path
import sqlite3


def save_prediction(model_name: str, account: dict, score: float) -> None:
    path = Path(os.getenv("CHURN_DB", Path(__file__).with_name("predictions.sqlite3")))
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY,
                model_name TEXT NOT NULL,
                inputs_json TEXT NOT NULL,
                score REAL NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
        """)
        db.execute(
            "INSERT INTO predictions (model_name, inputs_json, score) VALUES (?, ?, ?)",
            (model_name, json.dumps(account, sort_keys=True), score),
        )
