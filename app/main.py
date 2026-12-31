import logging
import secrets
import uuid
from contextlib import asynccontextmanager

import httpx
from fastapi import BackgroundTasks, Depends, FastAPI, File, Form, Header, HTTPException, Query, UploadFile
from pydantic import BaseModel, Field

from . import chatbot, config, db, features as feat, parsing, training
from .extractors import learned, similarity
from .vector import Store

log = logging.getLogger("cv-reader")
store: Store


@asynccontextmanager
async def lifespan(app: FastAPI):
    global store
    config.init_dirs()
    db.init()
    store = Store()
    yield
    store.close()


def auth(x_api_key: str = Header("")):
    if config.API_KEY and not secrets.compare_digest(x_api_key.encode(), config.API_KEY.encode()):
        raise HTTPException(401, "API key salah")


app = FastAPI(title="CV Reader", version="1.0", lifespan=lifespan, dependencies=[Depends(auth)])


def run_model(model: str, text: str, features: list) -> tuple[str, dict]:
    """model: similarity | ml | dl | ml:<versi> | dl:<versi>"""
    if model == "similarity":
        return model, similarity.extract(text, features)
    name, _, raw = model.partition(":")
    if name not in ("ml", "dl") or (raw and not raw.isdigit()):
        raise HTTPException(400, "Pilihan model: similarity, ml, dl, ml:<versi>, dl:<versi>")
    version = int(raw) if raw else db.active_version(name)
    if version is None:
        raise HTTPException(409, f"Belum ada model {name} aktif. Kirim koreksi lalu POST /train.")
    row = db.get_model(version)
    if not row or row["family"] != name:
        raise HTTPException(404, f"Model {name}:{version} tidak ada")
    try:
        return f"{name}:{version}", learned.extract(text, features, version)
    except ValueError as e:
        raise HTTPException(409, str(e))


@app.post("/extract")
def extract(
    file: UploadFile = File(...),
    model: str = Form(""),
    only: str = Form("", description="Batasi fitur, pisahkan koma. Kosong = semua"),
    save_history: bool = Form(True),
):
    content = file.file.read(config.MAX_UPLOAD_BYTES + 1)
    if len(content) > config.MAX_UPLOAD_BYTES:
        raise HTTPException(413, "File terlalu besar")
    try:
        text = parsing.extract_text(file.filename or "", content)
    except ValueError as e:
        raise HTTPException(415, str(e))
    except Exception:
        raise HTTPException(422, "File rusak atau tidak bisa dibaca")
    if not text:
        raise HTTPException(422, "Tidak ada teks. PDF hasil scan perlu OCR terlebih dahulu.")

    features = feat.load()
    if only:
        wanted = {n.strip() for n in only.split(",")}
        if unknown := wanted - {f.name for f in features}:
            raise HTTPException(400, f"Fitur tidak ada: {', '.join(sorted(unknown))}")
        features = [f for f in features if f.name in wanted]

    used, result = run_model(model or config.DEFAULT_MODEL, text, features)
    highlights = [{"feature": f.name, "value": result[f.name][:5]}
                  for f in sorted(features, key=lambda f: -f.weight) if result.get(f.name)]

    log_id = None
    if save_history:
        log_id = db.add_log(file.filename or "", used, text, result)
        store.upsert(log_id, text, {"filename": file.filename, "fields": result})
    return {"id": log_id, "model": used, "fields": result, "highlights": highlights,
            "missing": [f.name for f in features if not result.get(f.name)]}


class Feedback(BaseModel):
    fields: dict[str, list[str]]


def auto_train():
    try:
        log.info("auto-train: %s", training.train(config.AUTO_TRAIN_ALGORITHM))
    except ValueError as e:
        log.info("auto-train dilewati: %s", e)


@app.post("/feedback/{log_id}")
def feedback(log_id: str, body: Feedback, tasks: BackgroundTasks):
    """Kirim nilai yang BENAR. Fitur yang tidak dikirim memakai hasil ekstraksi sebelumnya."""
    row = db.get_log(log_id)
    if not row:
        raise HTTPException(404, "Log tidak ditemukan")
    if unknown := set(body.fields) - {f.name for f in feat.load()}:
        raise HTTPException(400, f"Fitur tidak ada: {', '.join(sorted(unknown))}")
    merged = (row["correction"] or row["result"]) | body.fields
    db.set_correction(log_id, merged)
    store.upsert(log_id, row["text"], {"filename": row["filename"], "fields": merged})
    total = len(db.corrected_logs())
    if config.AUTO_TRAIN_EVERY and not row["correction"] and total % config.AUTO_TRAIN_EVERY == 0:
        tasks.add_task(auto_train)
    return {"id": log_id, "fields": merged, "total_corrected": total}


@app.post("/train")
def train(algorithm: str = Query("logreg", description="logreg | svm | rf | knn (ml), mlp | bilstm (dl)"), force_activate: bool = False):
    try:
        return training.train(algorithm, force_activate)
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.get("/models")
def list_models():
    return {"default": config.DEFAULT_MODEL, "choices": ["similarity", "ml", "dl"],
            "algorithms": {"ml": list(learned.ML), "dl": list(learned.DL)},
            "embedding": config.EMBED_MODEL, "chat_llm": config.LLM_MODEL, "versions": db.list_models()}


@app.post("/models/{version}/activate")
def activate(version: int):
    """Jadikan versi ini aktif untuk keluarganya, ml atau dl (juga untuk rollback)."""
    if not db.activate(version):
        raise HTTPException(404, "Versi tidak ada")
    return {"active": version}


@app.get("/features")
def get_features():
    return feat.load()


@app.put("/features/{name}")
def put_feature(name: str, feature: feat.Feature):
    if name != feature.name:
        raise HTTPException(400, "Nama di URL dan body harus sama")
    items = {f.name: f for f in feat.load()}
    items[name] = feature
    feat.save(list(items.values()))
    return feature


@app.delete("/features/{name}")
def delete_feature(name: str):
    items = feat.load()
    keep = [f for f in items if f.name != name]
    if len(keep) == len(items):
        raise HTTPException(404, "Fitur tidak ada")
    feat.save(keep)
    return {"deleted": name}


@app.get("/history")
def history(limit: int = Query(20, ge=1, le=200)):
    return db.list_logs(limit)


@app.get("/history/search")
def search(q: str = Query(..., min_length=2), limit: int = Query(5, ge=1, le=50)):
    """Cari kandidat mirip query atau deskripsi lowongan."""
    return store.search(q, limit)


@app.post("/history/reindex")
def reindex():
    """Bangun ulang vector, dipakai setelah EMBED_MODEL diganti."""
    rows = db.all_logs()
    for r in rows:
        store.upsert(r["id"], r["text"], {"filename": r["filename"], "fields": r["correction"] or r["result"]})
    return {"reindexed": len(rows)}


@app.get("/history/{log_id}")
def history_detail(log_id: str):
    if row := db.get_log(log_id):
        return row
    raise HTTPException(404, "Log tidak ditemukan")


@app.delete("/history/{log_id}")
def history_delete(log_id: str):
    """Hapus CV dari SQLite dan vector (permintaan hapus data pribadi)."""
    if not db.delete_log(log_id):
        raise HTTPException(404, "Log tidak ditemukan")
    store.delete(log_id)
    db.delete_chats_about(log_id)
    return {"deleted": log_id}


class ChatIn(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    cv_id: str | None = None  # kosong = cari CV yang relevan dari vector
    session_id: str | None = Field(None, max_length=64)  # kirim ulang untuk melanjutkan obrolan
    top_k: int = Field(3, ge=1, le=10)


@app.post("/chat")
def chat(body: ChatIn):
    if not config.LLM_API_KEY:
        raise HTTPException(503, "LLM_API_KEY belum diisi")
    session = body.session_id or str(uuid.uuid4())
    turns = db.chat_turns(session)
    # satu sesi terikat pada satu CV, supaya isi CV lain tidak terbawa
    if turns and turns[0]["cv_id"] != body.cv_id:
        raise HTTPException(409, "session_id ini milik cv_id lain. Mulai sesi baru.")
    if body.cv_id:
        ids = [body.cv_id]
    else:
        query = " ".join([*(t["question"] for t in turns[-2:]), body.message])
        ids = [hit["id"] for hit in store.search(query, body.top_k)]
    rows = [r for r in map(db.get_log, ids) if r]
    if not rows:
        raise HTTPException(404, "CV tidak ditemukan")
    cvs = [{"id": r["id"], "filename": r["filename"], "text": r["text"],
            "fields": r["correction"] or r["result"]} for r in rows]
    history = [m for t in turns[-6:] for m in ({"role": "user", "content": t["question"]},
                                              {"role": "assistant", "content": t["answer"]})]
    try:
        answer = chatbot.ask(body.message, cvs, history)
    except (httpx.HTTPError, KeyError, IndexError, ValueError) as e:
        log.warning("LLM gagal: %s", e)
        raise HTTPException(502, f"LLM gagal: {type(e).__name__}")
    db.add_chat(session, body.cv_id, [r["id"] for r in rows], body.message, answer)
    return {"session_id": session, "answer": answer, "sources": [{"id": c["id"], "filename": c["filename"]} for c in cvs]}
