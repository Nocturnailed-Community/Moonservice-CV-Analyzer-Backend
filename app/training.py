"""Training dari log yang SUDAH dikoreksi manusia.

Hasil ekstraksi mentah sengaja tidak dipakai: model hanya akan mengulang kesalahannya sendiri.
"""
import hashlib
import re
import threading

from sklearn.metrics import f1_score

from . import db, features as feat
from .extractors import learned

MIN_TRAIN_DOCS = 5
_train_lock = threading.Lock()


def _norm(s: str) -> str:
    return re.sub(r"\W+", " ", s.lower()).strip()


def is_holdout(text: str) -> bool:
    # pembagian tetap berdasarkan isi: CV uji tidak pernah ikut training, di versi mana pun
    return int(hashlib.sha256(_norm(text).encode()).hexdigest(), 16) % 5 == 0


def label_lines(lines: list[str], correction: dict, features: list) -> list[str]:
    targets = [(f.name, _norm(v)) for f in features if f.type in ("section", "label")
               for v in correction.get(f.name, []) if _norm(v)]
    labels = []
    for line in lines:
        n = f" {_norm(line)} "
        labels.append(next((name for name, v in targets
                            if f" {v} " in n or (len(n.strip()) > 7 and n in f" {v} ")), learned.OTHER))
    return labels


def _score(model, classes, docs) -> float:
    y = [lb for _, labels in docs for lb in labels]
    pred = [p for x, _ in docs for p in learned.predict(model, classes, x)]
    wanted = sorted(set(y) - {learned.OTHER})
    return float(f1_score(y, pred, labels=wanted, average="macro", zero_division=0))


def train(algorithm: str = "logreg", force_activate: bool = False, template: str = "") -> dict:
    if algorithm not in learned.ALGORITHMS:
        raise ValueError(f"algorithm harus salah satu dari {learned.ALGORITHMS}")
    with _train_lock:
        features = feat.load()
        train_docs, test_docs, seen = [], [], set()
        for log in sorted(db.corrected_logs(template), key=lambda r: r["id"]):
            key = _norm(log["text"])
            if key in seen:  # CV yang diunggah berulang dihitung sekali
                continue
            seen.add(key)
            lines, x = learned.vectorize(log["text"], features)
            doc = (x, label_lines(lines, log["correction"], features))
            (test_docs if is_holdout(log["text"]) else train_docs).append(doc)
        if len(train_docs) < MIN_TRAIN_DOCS:
            raise ValueError(f"Butuh minimal {MIN_TRAIN_DOCS} CV terkoreksi untuk training, baru ada {len(train_docs)}.")
        if len({lb for _, labels in train_docs for lb in labels}) < 2:
            raise ValueError("Koreksi tidak cocok dengan teks CV mana pun; tidak ada label untuk dipelajari.")

        model, classes = learned.fit(algorithm, train_docs)
        has_test = any(lb != learned.OTHER for _, labels in test_docs for lb in labels)
        metrics = {"train_docs": len(train_docs), "test_docs": len(test_docs),
                   "f1_macro": _score(model, classes, test_docs) if has_test else None}

        family = learned.family(algorithm)
        current = db.active_version(family, template)
        if current and has_test:
            try:
                metrics["previous_f1_macro"] = _score(*learned.load(current), test_docs)
            except ValueError:  # embedding diganti: model lama tidak bisa dibandingkan
                current = None

        # model baru hanya aktif otomatis bila terukur tidak lebih buruk
        promote = force_activate or (has_test and (current is None or metrics["f1_macro"] >= metrics["previous_f1_macro"]))
        version = db.add_model(algorithm, family, metrics, template)
        learned.save(version, algorithm, model, classes, train_docs[0][0].shape[1])
        if promote:
            db.activate(version)
        return {"version": version, "template": template, "model": family, "algorithm": algorithm,
                "activated": bool(promote), "metrics": metrics}
