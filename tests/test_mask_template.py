import json

import httpx
import pytest
from fastapi.testclient import TestClient

from app.main import app

PEOPLE = [("Raka Wijaya", "Jl. Melati No. 5, Bandung", "Analis Data di PT Satu (2020 - 2022)"),
          ("Sela Hartono", "Jl. Kenanga 12, Bogor", "Desainer Produk di PT Dua (2019 - 2021)"),
          ("Bima Saputra", "Jl. Anggrek 8, Depok", "Staf Keuangan di PT Tiga (2018 - 2023)")]


def cv(name, addr, job):
    # template buatan: label "X: isi" dan heading tidak baku
    return (f"DATA DIRI\nNama Lengkap: {name}\nTempat Tinggal: {addr}\n"
            f"Kontak: {name.split()[0].lower()}@example.com / 0813-1111-2222\n\n"
            f"Jejak Karya\n{job}\n\nBekal Ilmu\nS1 Manajemen, Universitas Contoh\n")


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        c.headers.update({"X-API-Key": "test"})
        yield c


def upload(client, url, text, filename="cv.txt", **data):
    return client.post(url, files={"file": (filename, text.encode())}, data=data)


def test_learn_template(client):
    for name, addr, job in PEOPLE[:2]:
        fields = {"nama": [name], "alamat": [addr], "pengalaman": [job],
                  "pendidikan": ["S1 Manajemen, Universitas Contoh"], "sertifikasi": []}
        r = upload(client, "/templates/kantor_a/samples", cv(name, addr, job), fields=json.dumps(fields))
        assert r.status_code == 200, r.text
    profile = r.json()["profile"]
    assert profile["labels"] == {"nama lengkap": "nama", "tempat tinggal": "alamat"}
    assert profile["headings"] == {"jejak karya": "pengalaman", "bekal ilmu": "pendidikan"}

    name, addr, job = PEOPLE[2]
    r = upload(client, "/extract", cv(name, addr, job)).json()
    assert r["template"] == "kantor_a" and r["template_score"] >= 0.6
    assert r["fields"]["nama"] == [name]
    assert r["fields"]["alamat"] == [addr]
    assert r["fields"]["pengalaman"] == [job]
    assert r["fields"]["pendidikan"] == ["S1 Manajemen, Universitas Contoh"]
    other = upload(client, "/extract", "Ana Putri\n\nSkill\nPython\n").json()
    assert other["template"] is None


def test_template_model(client):
    for i in range(12):
        fields = {"pengalaman": [f"Teknisi di PT Contoh {i} (2020 - 2022)"], "sertifikasi": [],
                  "pendidikan": ["S1 Manajemen, Universitas Contoh"]}
        text = cv(f"Orang {'abcdefghijkl'[i]}xx", "Jl. Uji", fields["pengalaman"][0])
        assert upload(client, "/templates/kantor_b/samples", text, fields=json.dumps(fields)).status_code == 200
    res = client.post("/train", params={"template": "kantor_b", "force_activate": True}).json()
    assert res["template"] == "kantor_b"
    text = cv(*PEOPLE[0])
    used = upload(client, "/extract", text, model="ml", template="kantor_b").json()["model"]
    assert used == f"ml:{res['version']}"


@pytest.fixture
def llm(monkeypatch):
    sent = []

    def fake(url, **kw):
        sent.append(json.dumps(kw["json"]["messages"], ensure_ascii=False))
        body = {"choices": [{"message": {"content": "[NAMA_1] tinggal di [ALAMAT_1]."}}]}
        return httpx.Response(200, json=body, request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx, "post", fake)
    return sent


SECRETS = ["Raka", "Wijaya", "Melati", "raka@example.com", "0813-1111-2222", "nik 3273010101010001"]


def test_llm_masking(client, llm):
    text = cv(*PEOPLE[0]) + "NIK: 3273010101010001\nRaka aktif di github.com/rakaw\n"
    cid = upload(client, "/extract", text, filename="CV Raka Wijaya.txt", template="kantor_a").json()["id"]
    r = client.post("/chat", json={"message": "Di mana Raka Wijaya tinggal?", "cv_id": cid}).json()
    for secret in [*SECRETS[:5], "3273010101010001", "rakaw"]:
        assert secret.lower() not in llm[-1].lower(), secret
    assert r["masked"] and r["answer"] == "Raka Wijaya tinggal di Jl. Melati No. 5, Bandung."
    # giliran kedua: riwayat (tersimpan asli) tetap disamarkan
    client.post("/chat", json={"message": "lagi", "cv_id": cid, "session_id": r["session_id"]})
    assert "Wijaya" not in llm[-1] and "Melati" not in llm[-1]
    preview = client.get(f"/history/{cid}/masked").json()
    assert "Wijaya" not in preview["sent_to_llm"] and preview["hidden"] >= 5
    off = client.post("/chat", json={"message": "x", "cv_id": cid, "mask": False}).json()
    assert not off["masked"] and "Wijaya" in llm[-1]


def test_vector_masking(client, monkeypatch):
    from app import config
    hits = client.get("/history/search", params={"q": "Analis Data", "limit": 50, "mask": True}).json()
    assert hits and "Wijaya" not in json.dumps(hits)
    monkeypatch.setattr(config, "MASK_VECTOR", True)
    assert client.post("/history/reindex").status_code == 200
    stored = client.get("/history/search", params={"q": "Analis Data", "limit": 50}).json()
    assert all(h["masked"] for h in stored)
    for h in stored:
        for s in ["Wijaya", "Melati", "raka@", "Saputra"]:
            assert s not in json.dumps(h), (s, h)
    monkeypatch.setattr(config, "MASK_VECTOR", False)
    client.post("/history/reindex")


def test_delete_template(client):
    assert client.delete("/templates/kantor_b").status_code == 200
    assert client.put("/templates/auto", json={}).status_code == 422
