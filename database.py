import sqlite3

DB_PATH = "veritas.db"

def get_conn():
    return sqlite3.connect(DB_PATH)

def init_db():
    conn = get_conn()
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS feedback (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT DEFAULT (datetime('now')),
            input_type TEXT,
            url TEXT,
            text TEXT,
            predicted_label TEXT,
            predicted_p_real REAL,
            predicted_p_fake REAL,
            user_label TEXT
        )
    """)
    conn.commit()
    conn.close()

def insert_feedback(input_type, url, text, predicted_label, p_real, p_fake, user_label):
    conn = get_conn()
    cur = conn.cursor()
    cur.execute("""
        INSERT INTO feedback
        (input_type, url, text, predicted_label, predicted_p_real, predicted_p_fake, user_label)
        VALUES (?, ?, ?, ?, ?, ?, ?)
    """, (input_type, url, text, predicted_label, p_real, p_fake, user_label))
    conn.commit()
    conn.close()

def fetch_recent_feedback(limit=50):
    conn = get_conn()
    cur = conn.cursor()
    cur.execute("""
        SELECT id, created_at, input_type, url, predicted_label, predicted_p_real, predicted_p_fake, user_label
        FROM feedback
        ORDER BY id DESC
        LIMIT ?
    """, (limit,))
    rows = cur.fetchall()
    conn.close()
    return rows