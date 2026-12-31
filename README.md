# CV Reader Service

FastAPI untuk membaca CV (PDF, DOCX, TXT, MD).
- **Ekstraksi:** sentence transformer + machine learning / deep learning. Tanpa LLM.
- **Chatbot cek CV:** LLM lewat API OpenAI-compatible.
- **Belajar:** dari log yang sudah dikoreksi. **Riwayat:** SQLite + vector (Qdrant).

## Jalankan
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env      # isi API_KEY, EMBED_MODEL, LLM_API_KEY
uvicorn app.main:app --port 8000     # http://localhost:8000/docs
```
Start pertama mengunduh model transformer dari Hugging Face.
Docker / Dokploy: `docker compose up -d --build`. Semua request memakai header `X-API-Key`.

## Model ekstraksi (`model=`)
| Nilai | Isi | Perlu training |
|---|---|---|
| `similarity` | kemiripan embedding dengan heading dan contoh fitur | tidak |
| `ml` | `logreg`, `svm`, `rf`, `knn` di atas embedding | ya |
| `dl` | `mlp`, `bilstm` (PyTorch) di atas embedding | ya |
| `ml:3`, `dl:5` | versi tertentu | ya |

`email` dan `telepon` memakai regex, `skill` memakai daftar keyword, `nama` memakai aturan baris pertama.
ML/DL mempelajari fitur bertipe `section`. Transformer tidak di-fine-tune; yang dilatih klasifikatornya.

## Alur belajar
```bash
curl -X POST localhost:8000/extract -H "X-API-Key: $API_KEY" -F file=@samples/cv_contoh.txt

curl -X POST localhost:8000/feedback/<id> -H "X-API-Key: $API_KEY" -H 'Content-Type: application/json' \
  -d '{"fields":{"pengalaman":["Backend Developer di PT Maju Contoh (2023 - sekarang)"],"sertifikasi":[]}}'

curl -X POST "localhost:8000/train?algorithm=bilstm" -H "X-API-Key: $API_KEY"

curl -X POST localhost:8000/extract -H "X-API-Key: $API_KEY" -F file=@cv.pdf -F model=dl
```
- **Periksa semua fitur saat koreksi.** Fitur yang tidak dikirim dianggap benar dan ikut jadi data latih. Kirim `[]` untuk menghapus isi yang salah.
- Tulis nilai sesuai teks di CV. Untuk data latih, ekstrak tanpa `only`.
- Minimal 5 CV terkoreksi di data latih (praktiknya butuh jauh lebih banyak). Sekitar 20% CV jadi data uji tetap.
- Versi baru aktif bila F1-nya tidak lebih rendah dari versi aktif di keluarga yang sama. Rollback: `POST /models/{versi}/activate`.
- `AUTO_TRAIN_EVERY=10` dan `AUTO_TRAIN_ALGORITHM=logreg` untuk training otomatis.

## Belajar dari template CV tertentu
```bash
# ajarkan 2-3 contoh dari template yang sama (berkas + nilai yang benar)
curl -X POST localhost:8000/templates/kantor_a/samples -H "X-API-Key: $API_KEY" \
  -F file=@contoh1.pdf -F 'fields={"nama":["Budi Santoso"],"alamat":["Jl. Mawar 1"],"pengalaman":["Backend Developer di PT X"]}'

# CV berikutnya dideteksi otomatis (atau paksa: -F template=kantor_a)
curl -X POST localhost:8000/extract -H "X-API-Key: $API_KEY" -F file=@baru.pdf
```
Dipelajari: heading dan label `X: isi` milik tiap fitur, plus ciri template untuk deteksi (`TEMPLATE_THRESHOLD`).
Profil dihitung ulang setiap ada koreksi. Kelola lewat `GET /templates`, `PUT|DELETE /templates/{nama}`.
Aturan template dipakai oleh model `similarity`. Untuk ML/DL khusus template: `POST /train?template=kantor_a`
(perlu minimal 5 CV latih; tambahkan `force_activate=true` bila data uji belum ada), lalu `model=ml`.

Ini mengandalkan heading atau label teks. Template dua kolom bisa terbaca teracak dari PDF; cek hasilnya dengan contoh asli.

## Penyamaran data
- `MASK_LLM=true` (bawaan): nama, email, telepon, alamat, tanggal lahir, NIK, URL, dan isi fitur `sensitive: true`
  diganti `[NAMA_1]` dan sejenisnya sebelum dikirim ke LLM, lalu dikembalikan di jawaban. Per request: `"mask": false`.
  Siapa pun yang memegang API key bisa mematikannya.
- Cek hasilnya: `GET /history/{id}/masked`.
- `MASK_VECTOR=true`: isi vector store disamarkan (jalankan `POST /history/reindex`). Pencarian memakai nama jadi tidak berguna.
- Per pencarian: `GET /history/search?q=...&mask=true` menyamarkan hasilnya saja.
- SQLite tetap menyimpan data asli (dibutuhkan untuk training dan membuka samaran).
- **Penyamaran ini berbasis pola, bukan jaminan anonim.** Nama perusahaan, sekolah, nama referensi, atau data tanpa label bisa lolos.
  Tandai fitur lain sebagai `sensitive` bila perlu.

## Ganti model transformer
Ubah `EMBED_MODEL` di `.env`, restart, `POST /history/reindex`, lalu latih ulang (model lama ditolak dengan 409).
`HEADER_THRESHOLD` dan `LINE_THRESHOLD` perlu disetel ulang karena skala kemiripan tiap model berbeda.

## Chatbot
```bash
# tanya satu CV
curl -X POST localhost:8000/chat -H "X-API-Key: $API_KEY" -H 'Content-Type: application/json' \
  -d '{"message":"Cocok tidak untuk backend Python? Apa yang kurang?","cv_id":"<id>"}'

# tanpa cv_id: cari CV paling relevan dari vector
  -d '{"message":"Siapa yang berpengalaman FastAPI?","top_k":3}'
```
Kirim balik `session_id` untuk melanjutkan obrolan.
Provider lain cukup ganti `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL`.

## Lainnya
- Fitur: `features.yaml` atau `GET /features`, `PUT|DELETE /features/{nama}` (`headers`, `examples`, `weight`).
- Riwayat: `GET /history`, `GET /history/search?q=`, `GET|DELETE /history/{id}`. `save_history=false` agar tidak disimpan.

## Data pribadi dan produksi
- Chatbot mengirim isi CV (tersamar bila `MASK_LLM=true`) ke penyedia LLM. Minta persetujuan kandidat.
- Hapus CV juga menghapus vector dan sesi chat terkait. Model terlatih tidak ikut dihapus; latih ulang dan hapus file lama.
- Jawaban chatbot bisa salah, dan CV bisa berisi instruksi tersembunyi. Keputusan seleksi tetap oleh manusia.
- 1 worker saja (Qdrant embedded). PDF hasil scan perlu OCR.

## Test
`pytest -q` memakai sentence transformer mini berbobot acak, jadi hanya menguji alur, bukan akurasi.
Dengan model asli: `TEST_EMBED_MODEL=<nama model> pytest -q`.
