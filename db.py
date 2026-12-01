"""Warstwa SQLite: feedback (lubie / nie lubie), test A/B i nowi uzytkownicy.

Oceny historyczne zostaja w plikach CSV (dane wejsciowe modelu), a baza trzyma
to, co powstaje w trakcie dzialania aplikacji.
"""
from __future__ import annotations

import json
import os
import sqlite3
import time
from pathlib import Path
from typing import Any

DB_PATH = Path(os.environ.get("ISI_DB", Path(__file__).resolve().parent / "feedback.db"))

#: nowi uzytkownicy dostaja identyfikatory od tej wartosci w gore,
#: zeby nie kolidowac z userId z pliku ratings.csv
NEW_USER_OFFSET = 100_000

SCHEMA = """
CREATE TABLE IF NOT EXISTS feedback (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at INTEGER NOT NULL,
    user_id    INTEGER NOT NULL,
    movie_id   INTEGER NOT NULL,
    value      INTEGER NOT NULL,          -- 1 = lubie, -1 = nie lubie
    variant    TEXT    NOT NULL DEFAULT 'A',
    engine     TEXT    NOT NULL DEFAULT 'hybrid'
);
CREATE INDEX IF NOT EXISTS feedback_variant ON feedback(variant);

CREATE TABLE IF NOT EXISTS ab_assignment (
    user_id    INTEGER PRIMARY KEY,
    variant    TEXT    NOT NULL,
    created_at INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS new_user (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at INTEGER NOT NULL,
    liked      TEXT    NOT NULL           -- lista movieId w JSON
);
"""


def connect(path: Path | str | None = None) -> sqlite3.Connection:
    conn = sqlite3.connect(path or DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    return conn


def init_db(conn: sqlite3.Connection) -> None:
    conn.executescript(SCHEMA)
    conn.commit()


# ----------------------------------------------------------------- feedback
def add_feedback(
    conn: sqlite3.Connection,
    user_id: int,
    movie_id: int,
    value: int,
    variant: str = "A",
    engine: str = "hybrid",
) -> int:
    cur = conn.execute(
        "INSERT INTO feedback (created_at, user_id, movie_id, value, variant, engine)"
        " VALUES (?, ?, ?, ?, ?, ?)",
        (int(time.time()), int(user_id), int(movie_id), 1 if int(value) >= 0 else -1, variant, engine),
    )
    conn.commit()
    return int(cur.lastrowid or 0)


def feedback_for_user(conn: sqlite3.Connection, user_id: int) -> dict[int, int]:
    rows = conn.execute(
        "SELECT movie_id, value FROM feedback WHERE user_id = ? ORDER BY id",
        (int(user_id),),
    ).fetchall()
    return {int(row["movie_id"]): int(row["value"]) for row in rows}


def feedback_count(conn: sqlite3.Connection) -> int:
    return int(conn.execute("SELECT COUNT(*) AS c FROM feedback").fetchone()["c"])


# ------------------------------------------------------------------- test A/B
def assign_variant(conn: sqlite3.Connection, user_id: int, variant: str) -> str:
    """Zapisuje przydzial wariantu; jesli uzytkownik juz go ma, zwraca stary."""
    row = conn.execute("SELECT variant FROM ab_assignment WHERE user_id = ?", (int(user_id),)).fetchone()
    if row:
        return str(row["variant"])
    conn.execute(
        "INSERT INTO ab_assignment (user_id, variant, created_at) VALUES (?, ?, ?)",
        (int(user_id), variant, int(time.time())),
    )
    conn.commit()
    return variant


def ab_results(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    """Podsumowanie testu A/B: ile lajkow na wariant i jaki odsetek."""
    rows = conn.execute(
        """
        SELECT variant,
               COUNT(*)                                  AS total,
               SUM(CASE WHEN value > 0 THEN 1 ELSE 0 END) AS likes,
               COUNT(DISTINCT user_id)                    AS users
        FROM feedback
        GROUP BY variant
        ORDER BY variant
        """
    ).fetchall()
    out: list[dict[str, Any]] = []
    for row in rows:
        total = int(row["total"])
        likes = int(row["likes"] or 0)
        out.append(
            {
                "variant": str(row["variant"]),
                "total": total,
                "likes": likes,
                "dislikes": total - likes,
                "users": int(row["users"]),
                "like_rate": round(likes / total, 4) if total else 0.0,
            }
        )
    return out


# -------------------------------------------------------------- nowi uzytkownicy
def create_new_user(conn: sqlite3.Connection, liked: list[int]) -> int:
    """Zapisuje nowego uzytkownika (cold start) i zwraca jego identyfikator."""
    cur = conn.execute(
        "INSERT INTO new_user (created_at, liked) VALUES (?, ?)",
        (int(time.time()), json.dumps([int(m) for m in liked])),
    )
    conn.commit()
    return NEW_USER_OFFSET + int(cur.lastrowid or 0)


def get_new_user(conn: sqlite3.Connection, user_id: int) -> list[int] | None:
    """Lista filmow wskazanych przez nowego uzytkownika albo ``None``."""
    if int(user_id) < NEW_USER_OFFSET:
        return None
    row = conn.execute(
        "SELECT liked FROM new_user WHERE id = ?", (int(user_id) - NEW_USER_OFFSET,)
    ).fetchone()
    if not row:
        return None
    return [int(m) for m in json.loads(row["liked"])]


def is_new_user(user_id: int) -> bool:
    return int(user_id) >= NEW_USER_OFFSET
