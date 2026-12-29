"""Course state in studio.db. The caller owns the connection and transaction."""


def init(con):
    con.execute("""CREATE TABLE IF NOT EXISTS exercise_progress (
        exercise_id TEXT PRIMARY KEY, attempts INTEGER NOT NULL,
        solved INTEGER NOT NULL, answer TEXT NOT NULL, updated TEXT NOT NULL
    )""")


def read(con):
    rows = con.execute("SELECT exercise_id, attempts, solved, answer, updated FROM exercise_progress")
    return {key: dict(attempts=count, solved=bool(solved), answer=answer, updated=updated)
            for key, count, solved, answer, updated in rows}


def record(con, exercise_id, answer, correct):
    con.execute("""INSERT INTO exercise_progress (exercise_id, attempts, solved, answer, updated)
        VALUES (?, 1, ?, ?, strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
        ON CONFLICT(exercise_id) DO UPDATE SET
            attempts = attempts + 1, solved = max(solved, excluded.solved),
            answer = excluded.answer, updated = excluded.updated""", (exercise_id, int(correct), answer))
    return read(con)[exercise_id]
