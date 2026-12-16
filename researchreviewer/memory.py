import sqlite3
from contextlib import contextmanager
from pathlib import Path


DEFAULT_PATH = Path(__file__).resolve().parents[1] / ".researchreviewer" / "memory.db"
LANGUAGES = {"auto": "язык вопроса", "ru": "русский", "en": "английский"}
DETAILS = {"short": "кратко", "detailed": "подробно"}


class Memory:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.execute("""
                CREATE TABLE IF NOT EXISTS preferences (
                    browser_id TEXT PRIMARY KEY, language TEXT NOT NULL, detail TEXT NOT NULL
                )
            """)

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path, timeout=3)
        try:
            with db:
                yield db
        finally:
            db.close()

    def get(self, browser_id):
        with self.connect() as db:
            row = db.execute("SELECT language, detail FROM preferences WHERE browser_id = ?", (browser_id,)).fetchone()
        return {"language": row[0], "detail": row[1]} if row else None

    def update(self, browser_id, confirmed, preferences):
        if confirmed is not True:
            raise PermissionError("Для изменения памяти нужно подтверждение.")
        if preferences is not None:
            if not isinstance(preferences, dict) or set(preferences) != {"language", "detail"}:
                raise ValueError("Выберите язык и подробность ответа.")
            language, detail = preferences["language"], preferences["detail"]
            if not isinstance(language, str) or not isinstance(detail, str) or language not in LANGUAGES or detail not in DETAILS:
                raise ValueError("Недопустимый язык или подробность ответа.")

        with self.connect() as db:
            if preferences is None:
                db.execute("DELETE FROM preferences WHERE browser_id = ?", (browser_id,))
            else:
                db.execute("""INSERT INTO preferences(browser_id, language, detail) VALUES (?, ?, ?)
                    ON CONFLICT(browser_id) DO UPDATE SET language=excluded.language, detail=excluded.detail""",
                           (browser_id, language, detail))
        return preferences


def model_preferences(preferences):
    if not preferences:
        return None
    return {"language": LANGUAGES[preferences["language"]], "detail": DETAILS[preferences["detail"]]}
