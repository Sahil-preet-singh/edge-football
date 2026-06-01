from pathlib import Path
import sqlite3
import threading
import queue

BASE_DIR = Path(__file__).resolve().parent
DATABASE_DIR = BASE_DIR / "data-base"
DATABASE_NAME = DATABASE_DIR / "football_analysis.db"


class DatabasePipeline:
    def __init__(self, max_queue_size=128):
        self.stopped = False
        self.Q = queue.Queue(maxsize=max_queue_size)

        DATABASE_DIR.mkdir(parents=True, exist_ok=True)
        self.create_database()

    def create_database(self):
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

    def start(self):
        t = threading.Thread(target=self.update, args=())
        t.daemon = True
        t.start()
        return self

    def update(self):
        # Keep one connection open for the worker thread
        conn = sqlite3.connect(DATABASE_NAME)
        cursor = conn.cursor()

        while True:
            if self.stopped and self.Q.empty():
                break

            try:
                formation, route_type, timestamp = self.Q.get(timeout=0.1)

                cursor.execute("""
                INSERT INTO plays (formation, route_type, timestamp)
                VALUES (?, ?, ?)
                """, (formation, route_type, timestamp))

                conn.commit()

            except queue.Empty:
                continue

        conn.close()

    def save_play(self, formation, route_type, timestamp):
        if not self.Q.full():
            self.Q.put((formation, route_type, timestamp))

    def stop(self):
        self.stopped = True