import json
import httpx
import pytest
from fastapi.testclient import TestClient

from app.main import app

H = {"X-API-Key": "test"}
NAMES = ["Andi", "Budi", "Citra", "Dewi", "Eko", "Fajar", "Gita", "Hadi", "Intan", "Joko",
         "Kiki", "Lina", "Made", "Nina", "Oki", "Putri", "Rudi", "Sari", "Tono", "Wati"]


def cv(name, i):
    # heading tidak baku ("Riwayat Karier"): rules gagal, model harus belajar
    return (f"{name} Pratama\n{name.lower()}@example.com\n\nRiwayat Karier\n"
            f"Software Engineer di PT Contoh {i} (20{10 + i % 12} - sekarang)\n\n"
            f"Skill\nPython, Docker\n")


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        c.headers.update(H)
        yield c


def post(client, text, **data):
    return client.post("/extract", files={"file": ("cv.txt", text.encode())}, data=data)


def test_auth(client):
    assert client.get("/features", headers={"X-API-Key": "salah"}).status_code == 401


def test_extract_and_search(client):
    r = post(client, open("samples/cv_contoh.txt").read()).json()
    assert r["model"] == "similarity"
    assert r["fields"]["nama"] == ["Budi Santoso"]
    assert r["fields"]["email"] == ["budi.santoso@example.com"]
    assert r["fields"]["telepon"] == ["0812-3456-7890"]
    assert "fastapi" in r["fields"]["skill"]
    assert client.get("/history/search", params={"q": "backend fastapi"}).json()[0]["id"] == r["id"]
    assert client.delete(f"/history/{r['id']}").status_code == 200
    assert client.get("/history/search", params={"q": "backend fastapi"}).json() == []


def test_custom_feature(client):
    f = {"name": "linkedin", "type": "regex", "regex": r"linkedin\.com/in/[\w-]+", "weight": 4}
    assert client.put("/features/linkedin", json=f).status_code == 200
    r = post(client, "Ana Lestari\nlinkedin.com/in/ana-l", only="linkedin").json()
    assert r["fields"] == {"linkedin": ["linkedin.com/in/ana-l"]}
    assert client.delete("/features/linkedin").status_code == 200


def test_errors(client):
    assert client.post("/train").status_code == 400
    assert post(client, "x y z", model="ml").status_code == 409
    assert post(client, "x y z", model="llm").status_code == 400
    assert client.post("/extract", files={"file": ("a.exe", b"x")}).status_code == 415
    assert client.post("/extract", files={"file": ("a.pdf", b"rusak")}).status_code == 422


def test_learn_from_feedback(client):
    for i, name in enumerate(NAMES):
        r = post(client, cv(name, i)).json()
        fix = {"pengalaman": [cv(name, i).splitlines()[4]], "pendidikan": [], "sertifikasi": []}
        assert client.post(f"/feedback/{r['id']}", json={"fields": fix}).status_code == 200
    for algo in ["logreg", "svm", "rf", "knn", "mlp", "bilstm"]:
        res = client.post("/train", params={"algorithm": algo, "force_activate": True})
        assert res.status_code == 200, res.text
        print(res.json())
        family = res.json()["model"]
        r = post(client, cv("Zaki", 3), model=family).json()
        assert r["model"] == f"{family}:{res.json()['version']}"
        assert r["fields"]["pengalaman"] == ["Software Engineer di PT Contoh 3 (2013 - sekarang)"], algo
    assert client.post("/models/1/activate").json() == {"active": 1}
    assert post(client, cv("Yani", 4), model="ml").json()["model"] == "ml:1"
    assert post(client, cv("Yani", 4), model="dl").json()["model"] == "dl:6"
    assert post(client, cv("Yani", 4), model="dl:1").status_code == 404


def test_embedding_changed(client, monkeypatch):
    from app import config
    from app.extractors import learned
    learned._cache.clear()
    monkeypatch.setattr(config, "EMBED_MODEL", "model-lain")
    assert post(client, cv("Vera", 1), model="ml").status_code == 409


def test_chat(client, monkeypatch):
    sent = []

    def fake(url, **kw):
        sent.append((url, kw))
        body = {"choices": [{"message": {"content": "Dia menguasai Python."}}]}
        return httpx.Response(200, json=body, request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx, "post", fake)
    a = post(client, cv("Rina", 7)).json()["id"]
    b = post(client, cv("Sinta", 8)).json()["id"]
    r = client.post("/chat", json={"message": "skillnya apa?", "cv_id": a}).json()
    assert r["sources"][0]["id"] == a
    client.post("/chat", json={"message": "lalu?", "cv_id": a, "session_id": r["session_id"]})
    url, kw = sent[-1]
    assert url.endswith("/chat/completions") and kw["headers"]["Authorization"] == "Bearer sk-test"
    assert [m["role"] for m in kw["json"]["messages"]] == ["system", "user", "assistant", "user"]
    system = kw["json"]["messages"][0]["content"]
    assert "[NAMA_1]" in system and "Rina" not in system and "Sinta" not in system
    other = {"message": "x", "cv_id": b, "session_id": r["session_id"]}
    assert client.post("/chat", json=other).status_code == 409
    many = client.post("/chat", json={"message": "siapa yang bisa python?"}).json()
    assert len(many["sources"]) == 3
    assert client.delete(f"/history/{a}").status_code == 200
    from app import db
    assert db.chat_turns(r["session_id"]) == []
    assert client.post("/history/reindex").json()["reindexed"] > 0
