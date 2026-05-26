from pathlib import Path
import sqlite3

BASE_DIR = Path(__file__).resolve().parent
DATABASE_DIR = BASE_DIR / "data-base"
DATABASE_NAME = DATABASE_DIR / "football_analysis.db"

def create_database():

    DATABASE_DIR.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(DATABASE_NAME)

    cursor = conn.cursor()

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS plays (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        formation TEXT,
        route_type TEXT,
        timestamp TEXT
    )
    """)

    conn.commit()
    conn.close()

    print("Database and table created!")


def save_play(formation, route_type, timestamp):

    DATABASE_DIR.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(DATABASE_NAME)

    cursor = conn.cursor()

    cursor.execute("""
    INSERT INTO plays (formation, route_type, timestamp)
    VALUES (?, ?, ?)
    """, (formation, route_type, timestamp))

    conn.commit()
    conn.close()

    print("Play saved to database!")