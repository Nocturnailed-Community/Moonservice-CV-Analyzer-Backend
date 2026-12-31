"""Log ekstraksi, koreksi, dan registry model di SQLite."""
import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone

from . import config


@contextmanager
def conn():
    c = sqlite3.connect(config.DATA_DIR / "app.db", timeout=30)
    c.row_factory = sqlite3.Row
    try:
        with c:
            yield c
    finally:
        c.close()


def init() -> None:
    with conn() as c:
        c.executescript("""
        CREATE TABLE IF NOT EXISTS logs(
            id TEXT PRIMARY KEY, created_at TEXT, filename TEXT, model TEXT,
            text TEXT, result TEXT, correction TEXT, corrected_at TEXT);
        CREATE TABLE IF NOT EXISTS models(
            version INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT, algorithm TEXT, family TEXT,
            metrics TEXT, active INTEGER DEFAULT 0);
        CREATE TABLE IF NOT EXISTS chats(
            id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT, cv_id TEXT, refs TEXT,
            question TEXT, answer TEXT, created_at TEXT);
        """)


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def add_log(filename: str, model: str, text: str, result: dict) -> str:
    log_id = str(uuid.uuid4())
    with conn() as c:
        c.execute("INSERT INTO logs(id,created_at,filename,model,text,result) VALUES(?,?,?,?,?,?)",
                  (log_id, now(), filename, model, text, json.dumps(result, ensure_ascii=False)))
    return log_id


def _row(r) -> dict:
    d = dict(r)
    for k in ("result", "correction", "metrics"):
        if d.get(k):
            d[k] = json.loads(d[k])
    return d


def get_log(log_id: str) -> dict | None:
    with conn() as c:
        r = c.execute("SELECT * FROM logs WHERE id=?", (log_id,)).fetchone()
    return _row(r) if r else None


def list_logs(limit: int) -> list[dict]:
    with conn() as c:
        rows = c.execute("SELECT id,created_at,filename,model,correction IS NOT NULL AS corrected "
                         "FROM logs ORDER BY created_at DESC LIMIT ?", (limit,)).fetchall()
    return [dict(r) for r in rows]


def set_correction(log_id: str, fields: dict) -> None:
    with conn() as c:
        c.execute("UPDATE logs SET correction=?, corrected_at=? WHERE id=?",
                  (json.dumps(fields, ensure_ascii=False), now(), log_id))


def corrected_logs() -> list[dict]:
    with conn() as c:
        rows = c.execute("SELECT id,text,correction FROM logs WHERE correction IS NOT NULL").fetchall()
    return [_row(r) for r in rows]


def delete_log(log_id: str) -> bool:
    with conn() as c:
        return c.execute("DELETE FROM logs WHERE id=?", (log_id,)).rowcount > 0


def add_model(algorithm: str, family: str, metrics: dict) -> int:
    with conn() as c:
        return c.execute("INSERT INTO models(created_at,algorithm,family,metrics) VALUES(?,?,?,?)",
                         (now(), algorithm, family, json.dumps(metrics))).lastrowid


def list_models() -> list[dict]:
    with conn() as c:
        return [_row(r) for r in c.execute("SELECT * FROM models ORDER BY version DESC")]


def get_model(version: int) -> dict | None:
    with conn() as c:
        r = c.execute("SELECT * FROM models WHERE version=?", (version,)).fetchone()
    return _row(r) if r else None


def activate(version: int) -> bool:
    """Satu versi aktif per keluarga (ml dan dl)."""
    row = get_model(version)
    if not row:
        return False
    with conn() as c:
        c.execute("UPDATE models SET active=(version=?) WHERE family=?", (version, row["family"]))
    return True


def active_version(family: str) -> int | None:
    with conn() as c:
        r = c.execute("SELECT version FROM models WHERE active=1 AND family=?", (family,)).fetchone()
    return r["version"] if r else None


def all_logs() -> list[dict]:
    with conn() as c:
        return [_row(r) for r in c.execute("SELECT * FROM logs")]


def chat_turns(session_id: str) -> list[dict]:
    with conn() as c:
        return [dict(r) for r in c.execute("SELECT * FROM chats WHERE session_id=? ORDER BY id", (session_id,))]


def add_chat(session_id: str, cv_id: str | None, refs: list[str], question: str, answer: str) -> None:
    with conn() as c:
        c.execute("INSERT INTO chats(session_id,cv_id,refs,question,answer,created_at) VALUES(?,?,?,?,?,?)",
                  (session_id, cv_id, ",".join(refs), question, answer, now()))


def delete_chats_about(log_id: str) -> None:
    """Hapus seluruh sesi yang pernah memakai CV ini."""
    with conn() as c:
        c.execute("DELETE FROM chats WHERE session_id IN (SELECT session_id FROM chats WHERE instr(refs,?))", (log_id,))
