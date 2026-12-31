import json
import logging
import secrets
import uuid
from contextlib import asynccontextmanager

import httpx
from fastapi import BackgroundTasks, Depends, FastAPI, File, Form, Header, HTTPException, Path, Query, UploadFile
from pydantic import BaseModel, Field

from . import chatbot, config, db, features as feat, parsing, templates, training
from .anonymize import Anonymizer, masked_record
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


def index(log_id: str, filename: str, text: str, fields: dict, template: str) -> None:
    """Simpan ke vector; disamarkan bila MASK_VECTOR=true."""
    if config.MASK_VECTOR:
        text, fields, filename = masked_record(text, fields, feat.load(), filename)
        store.delete(log_id)  # jumlah potongan bisa berubah
    store.upsert(log_id, text, {"filename": filename, "fields": fields,
                                "template": template, "masked": config.MASK_VECTOR})


def pick_template(requested: str, text: str) -> tuple[str, float | None]:
    """requested: auto | none | <nama template>"""
    if requested == "none":
        return "", None
    if requested != "auto":
        if not db.get_template(requested):
            raise HTTPException(404, f"Template '{requested}' tidak ada")
        return requested, None
    scored = [(templates.match_score(text, t["profile"]), t["name"]) for t in db.list_templates() if t["profile"]]
    score, name = max(scored, default=(0.0, ""))
    return (name, round(score, 2)) if score >= config.TEMPLATE_THRESHOLD else ("", None)


def relearn(name: str) -> dict:
    features = feat.load()
    samples = [(r["text"], r["correction"]) for r in db.corrected_logs(name)]
    profile = templates.learn(samples, features) if samples else {}
    db.save_template(name, profile=profile)
    return profile


def run_model(model: str, text: str, features: list, template: str = "") -> tuple[str, dict]:
    """model: similarity | ml | dl | ml:<versi> | dl:<versi>"""
    if model == "similarity":
        result = similarity.extract(text, features)
        row = db.get_template(template) if template else None
        if row and row["profile"]:
            result = templates.apply(text, row["profile"], features, result)
        return model, result
    name, _, raw = model.partition(":")
    if name not in ("ml", "dl") or (raw and not raw.isdigit()):
        raise HTTPException(400, "Pilihan model: similarity, ml, dl, ml:<versi>, dl:<versi>")
    # model khusus template didahulukan, lalu model umum
    version = int(raw) if raw else (db.active_version(name, template) or db.active_version(name))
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
    template: str = Form("auto", description="auto | none | nama template"),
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

    chosen, score = pick_template(template, text)
    used, result = run_model(model or config.DEFAULT_MODEL, text, features, chosen)
    highlights = [{"feature": f.name, "value": result[f.name][:5]}
                  for f in sorted(features, key=lambda f: -f.weight) if result.get(f.name)]

    log_id = None
    if save_history:
        log_id = db.add_log(file.filename or "", used, text, result, chosen)
        index(log_id, file.filename or "", text, result, chosen)
    return {"id": log_id, "model": used, "template": chosen or None, "template_score": score, "fields": result, "highlights": highlights,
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
    index(log_id, row["filename"], row["text"], merged, row["template"])
    if row["template"]:
        relearn(row["template"])
    total = len(db.corrected_logs())
    if config.AUTO_TRAIN_EVERY and not row["correction"] and total % config.AUTO_TRAIN_EVERY == 0:
        tasks.add_task(auto_train)
    return {"id": log_id, "fields": merged, "total_corrected": total}


@app.post("/train")
def train(algorithm: str = Query("logreg", description="logreg | svm | rf | knn (ml), mlp | bilstm (dl)"), force_activate: bool = False, template: str = ""):
    """template kosong = model umum dari semua CV terkoreksi."""
    if template and not db.get_template(template):
        raise HTTPException(404, "Template tidak ada")
    try:
        return training.train(algorithm, force_activate, template)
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
def search(q: str = Query(..., min_length=2), limit: int = Query(5, ge=1, le=50), mask: bool = False):
    """Cari kandidat mirip query atau deskripsi lowongan."""
    hits = store.search(q, limit)
    if not mask:
        return hits
    for hit in hits:
        if row := db.get_log(hit["id"]):
            text, fields, filename = masked_record(
                row["text"], row["correction"] or row["result"], feat.load(), row["filename"])
            hit.update(fields=fields, filename=filename, snippet=text[:300], masked=True)
    return hits


@app.post("/history/reindex")
def reindex():
    """Bangun ulang vector, dipakai setelah EMBED_MODEL diganti."""
    rows = db.all_logs()
    for r in rows:
        index(r["id"], r["filename"], r["text"], r["correction"] or r["result"], r["template"])
    return {"reindexed": len(rows)}


@app.get("/history/{log_id}")
def history_detail(log_id: str):
    if row := db.get_log(log_id):
        return row
    raise HTTPException(404, "Log tidak ditemukan")


@app.delete("/history/{log_id}")
def history_delete(log_id: str):
    """Hapus CV dari SQLite dan vector (permintaan hapus data pribadi)."""
    row = db.get_log(log_id)
    if not row or not db.delete_log(log_id):
        raise HTTPException(404, "Log tidak ditemukan")
    if row["template"]:
        relearn(row["template"])
    store.delete(log_id)
    db.delete_chats_about(log_id)
    return {"deleted": log_id}


class ChatIn(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    cv_id: str | None = None  # kosong = cari CV yang relevan dari vector
    session_id: str | None = Field(None, max_length=64)  # kirim ulang untuk melanjutkan obrolan
    top_k: int = Field(3, ge=1, le=10)
    mask: bool | None = None  # kosong = ikut MASK_LLM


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
    def as_cv(r):
        return {"id": r["id"], "filename": r["filename"], "text": r["text"],
                "fields": r["correction"] or r["result"]}

    cvs = [as_cv(r) for r in rows]
    past = {i for t in turns for i in t["refs"].split(",") if i} - {c["id"] for c in cvs}
    also = [as_cv(r) for r in map(db.get_log, past) if r]
    mask = config.MASK_LLM if body.mask is None else body.mask
    history = [m for t in turns[-6:] for m in ({"role": "user", "content": t["question"]},
                                              {"role": "assistant", "content": t["answer"]})]
    try:
        answer = chatbot.ask(body.message, cvs, history, feat.load(), mask, also)
    except (httpx.HTTPError, KeyError, IndexError, ValueError) as e:
        log.warning("LLM gagal: %s", e)
        raise HTTPException(502, f"LLM gagal: {type(e).__name__}")
    db.add_chat(session, body.cv_id, [r["id"] for r in rows], body.message, answer)
    return {"session_id": session, "answer": answer, "masked": mask, "sources": [{"id": c["id"], "filename": c["filename"]} for c in cvs]}


@app.get("/history/{log_id}/masked")
def masked_preview(log_id: str):
    """Lihat persis bentuk CV yang dikirim ke LLM saat penyamaran aktif."""
    row = db.get_log(log_id)
    if not row:
        raise HTTPException(404, "Log tidak ditemukan")
    cv = {"id": log_id, "filename": row["filename"], "text": row["text"],
          "fields": row["correction"] or row["result"]}
    anon = Anonymizer()
    anon.learn(cv["text"], cv["fields"], feat.load())
    messages = chatbot.build_messages("", [cv], [], anon)
    return {"sent_to_llm": messages[0]["content"], "hidden": len(anon.mapping)}


class TemplateIn(BaseModel):
    description: str = ""


TEMPLATE_NAME = r"^[a-z0-9_-]{1,40}$"
RESERVED = {"auto", "none"}  # dipakai sebagai pilihan di /extract


def check_name(name: str) -> None:
    if name in RESERVED:
        raise HTTPException(422, "Nama 'auto' dan 'none' tidak boleh dipakai")


@app.put("/templates/{name}")
def put_template(body: TemplateIn, name: str = Path(pattern=TEMPLATE_NAME)):
    check_name(name)
    db.save_template(name, description=body.description)
    return db.get_template(name)


@app.get("/templates")
def get_templates():
    return db.list_templates()


@app.delete("/templates/{name}")
def remove_template(name: str):
    if not db.delete_template(name):
        raise HTTPException(404, "Template tidak ada")
    return {"deleted": name}


@app.post("/templates/{name}/samples")
def add_sample(
    name: str = Path(pattern=TEMPLATE_NAME),
    file: UploadFile = File(...),
    fields: str = Form(..., description='JSON nilai yang benar, mis. {"nama":["Budi"]}'),
):
    """Ajarkan satu contoh CV dari template ini (ekstrak + koreksi dalam satu langkah)."""
    check_name(name)
    try:
        body = Feedback(fields=json.loads(fields))
    except (ValueError, TypeError):
        raise HTTPException(400, "fields harus JSON {fitur: [nilai]}")
    if unknown := set(body.fields) - {f.name for f in feat.load()}:
        raise HTTPException(400, f"Fitur tidak ada: {', '.join(sorted(unknown))}")
    db.save_template(name)
    done = extract(file=file, model="similarity", only="", save_history=True, template=name)
    feedback(done["id"], body, BackgroundTasks())
    return {"id": done["id"], "template": name, "profile": db.get_template(name)["profile"]}
