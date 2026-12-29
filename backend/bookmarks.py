"""Lecture and chapter numbers are zero-based, just like the course routes."""


def init(con):
    con.execute("""CREATE TABLE IF NOT EXISTS course_bookmarks (
        id INTEGER PRIMARY KEY, lecture INTEGER NOT NULL, chapter INTEGER NOT NULL,
        UNIQUE(lecture, chapter)
    )""")


def read(con):
    return [dict(lecture=i, chapter=j) for i, j in
            con.execute("SELECT lecture, chapter FROM course_bookmarks ORDER BY id DESC")]


def set_bookmark(con, lecture, chapter, active):
    if active:
        con.execute("INSERT OR IGNORE INTO course_bookmarks(lecture, chapter) VALUES (?, ?)", (lecture, chapter))
    else:
        con.execute("DELETE FROM course_bookmarks WHERE lecture=? AND chapter=?", (lecture, chapter))
