"""Model terlatih (ML scikit-learn / DL PyTorch) di atas sentence embedding, per baris CV."""
import json
import threading

import joblib
import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from torch import nn

from .. import config, encoder
from ..features import Feature
from ..parsing import clean_lines
from . import rules

OTHER = "other"
ML = {
    "logreg": lambda n: LogisticRegression(max_iter=3000, class_weight="balanced", C=10.0),
    "svm": lambda n: SVC(class_weight="balanced", C=10.0),
    "rf": lambda n: RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42),
    "knn": lambda n: KNeighborsClassifier(n_neighbors=min(5, n), weights="distance", metric="cosine"),
}
DL = ("mlp", "bilstm")
ALGORITHMS = [*ML, *DL]
_cache: dict[int, tuple] = {}
_lock = threading.Lock()


def family(algorithm: str) -> str:
    return "dl" if algorithm in DL else "ml"


def vectorize(text: str, features: list[Feature]) -> tuple[list[str], np.ndarray]:
    """Per baris: embedding baris + embedding heading di atasnya + posisi dan bentuk baris."""
    lines = clean_lines(text)
    if not lines:
        return [], np.zeros((0, 0), dtype=np.float32)
    heading, headings = "", []
    for i, ln in enumerate(lines):
        # heading: yang dikenal, atau baris pendek tanpa angka/koma (setelah bagian identitas)
        if rules.header_of(ln, features) or (i > 1 and len(ln.split()) <= 3 and not any(c.isdigit() or c in ",.@|" for c in ln)):
            heading = ln
        headings.append(heading or "-")
    emb = encoder.encode(lines + headings)
    extra = np.array([[i / len(lines), float(i < 5), min(len(ln.split()), 30) / 30,
                       float(any(c.isdigit() for c in ln)), float(ln == h)]
                      for i, (ln, h) in enumerate(zip(lines, headings))], dtype=np.float32)
    return lines, np.hstack([emb[:len(lines)], emb[len(lines):], extra])


class Net(nn.Module):
    def __init__(self, kind: str, dim: int, classes: int, hidden: int = 128):
        super().__init__()
        self.kind = kind
        if kind == "bilstm":  # membaca urutan baris satu dokumen
            self.body = nn.LSTM(dim, hidden // 2, batch_first=True, bidirectional=True)
        else:
            self.body = nn.Sequential(nn.Linear(dim, hidden), nn.ReLU(), nn.Dropout(0.2))
        self.head = nn.Linear(hidden, classes)

    def forward(self, x):  # x: (baris, dim), satu dokumen
        h = self.body(x.unsqueeze(0))[0].squeeze(0) if self.kind == "bilstm" else self.body(x)
        return self.head(h)


def fit(algorithm: str, docs: list[tuple[np.ndarray, list[str]]]):
    """docs: [(matriks baris, label per baris)] -> (model, daftar kelas)."""
    classes = sorted({lb for _, labels in docs for lb in labels})
    x = np.vstack([d for d, _ in docs])
    y = np.array([classes.index(lb) for _, labels in docs for lb in labels])
    if algorithm in ML:
        return ML[algorithm](len(y)).fit(x, y), classes

    torch.manual_seed(42)
    net = Net(algorithm, x.shape[1], len(classes))
    counts = np.bincount(y, minlength=len(classes))
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(np.sqrt(len(y) / counts), dtype=torch.float32))
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-2)
    data = [(torch.from_numpy(d), torch.tensor([classes.index(lb) for lb in labels])) for d, labels in docs]
    net.train()
    for _ in range(40):
        for i in torch.randperm(len(data)).tolist():
            opt.zero_grad()
            loss_fn(net(data[i][0]), data[i][1]).backward()
            opt.step()
    return net.eval(), classes


def predict(model, classes: list[str], x: np.ndarray) -> list[str]:
    if isinstance(model, Net):
        with torch.no_grad():
            idx = model(torch.from_numpy(x)).argmax(1).tolist()
    else:
        idx = model.predict(x)
    return [classes[i] for i in idx]


def save(version: int, algorithm: str, model, classes: list[str], dim: int) -> None:
    meta = {"algorithm": algorithm, "classes": classes, "dim": dim,
            "embed_model": config.EMBED_MODEL, "embed_prefix": config.EMBED_PREFIX}
    (config.MODEL_DIR / f"v{version}.json").write_text(json.dumps(meta))
    if algorithm in DL:
        torch.save(model.state_dict(), config.MODEL_DIR / f"v{version}.pt")
    else:
        joblib.dump(model, config.MODEL_DIR / f"v{version}.joblib")


def load(version: int) -> tuple:
    with _lock:
        if version not in _cache:
            meta = json.loads((config.MODEL_DIR / f"v{version}.json").read_text())
            if (meta["embed_model"], meta["embed_prefix"]) != (config.EMBED_MODEL, config.EMBED_PREFIX):
                raise ValueError(f"Model v{version} dilatih dengan embedding '{meta['embed_model']}'. Latih ulang.")
            if meta["algorithm"] in DL:
                net = Net(meta["algorithm"], meta["dim"], len(meta["classes"]))
                net.load_state_dict(torch.load(config.MODEL_DIR / f"v{version}.pt", weights_only=True))
                _cache[version] = (net.eval(), meta["classes"])
            else:  # hanya memuat file buatan service ini sendiri
                _cache[version] = (joblib.load(config.MODEL_DIR / f"v{version}.joblib"), meta["classes"])
        return _cache[version]


def extract(text: str, features: list[Feature], version: int) -> dict[str, list[str]]:
    model, classes = load(version)
    result = rules.extract(text, features)
    lines, x = vectorize(text, features)
    if not lines:
        return result
    labels = predict(model, classes, x)
    for f in features:
        if f.type in ("section", "label") and f.name in classes:
            found = [ln for ln, lb in zip(lines, labels) if lb == f.name and not rules.header_of(ln, features)]
            if f.type == "label":  # buang "Label:" di depan nilai
                found = [ln.partition(":")[2].strip() or ln for ln in found]
            result[f.name] = list(dict.fromkeys(found))
    return result
