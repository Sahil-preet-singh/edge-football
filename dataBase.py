#!/usr/bin/env python3

import sqlite3

DATABASE_NAME = "football_analysis.db"


def create_database():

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

    conn = sqlite3.connect(DATABASE_NAME)

    cursor = conn.cursor()

    cursor.execute("""
    INSERT INTO plays (formation, route_type, timestamp)
    VALUES (?, ?, ?)
    """, (formation, route_type, timestamp))

    conn.commit()
    conn.close()

    print("Play saved to database!")