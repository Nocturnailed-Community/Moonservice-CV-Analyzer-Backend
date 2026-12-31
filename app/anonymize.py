"""Penyamaran data pribadi yang bisa dikembalikan: nilai asli -> [JENIS_n] -> nilai asli.

Peta placeholder hanya ada di memori server selama satu request; tidak dikirim ke LLM.
"""
import re

from . import db
from .extractors.rules import COMMON_HEADERS, NOT_NAMES
from .features import Feature
from .templates import split_label
from .parsing import clean_lines

PATTERNS = [
    ("EMAIL", r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
    ("URL", r"(?:https?://|www\.)[^\s|,;<>]+|(?:linkedin|github|gitlab|instagram)\.com/[^\s|,;<>]+"),
    ("NIK", r"(?<!\d)\d{16}(?!\d)"),
    ("TELP", r"(?<!\w)(?:\+62|62|0)(?:[\s().-]{0,2}\d){8,12}(?!\d)"),
]
# baris "Label: isi" yang isinya selalu disamarkan
LABELS = {
    "NAMA": r"nama(?: lengkap)?|full ?name|name",
    "ALAMAT": r"alamat(?: rumah| domisili)?|tempat tinggal|domisili|address",
    "LAHIR": r"tempat[ ,/]*(?:dan )?(?:tanggal|tgl\.?) lahir|ttl|tanggal lahir|date of birth|birth ?date",
    "PRIBADI": r"agama|religion|jenis kelamin|gender|status(?: pernikahan| perkawinan)?|marital status|nik|no\.? ktp",
}


class Anonymizer:
    def __init__(self):
        self.mapping: dict[str, str] = {}   # placeholder -> asli
        self._known: dict[str, str] = {}    # asli (lowercase) -> placeholder
        self._count: dict[str, int] = {}

    def _add(self, kind: str, value: str, alias_of: str | None = None) -> str:
        value = value.strip(" .,;:|")
        key = value.lower()
        if len(key) < 3:
            return ""
        if key not in self._known:
            if alias_of:
                self._known[key] = alias_of
            else:
                self._count[kind] = self._count.get(kind, 0) + 1
                token = f"[{kind}_{self._count[kind]}]"
                self._known[key], self.mapping[token] = token, value
        return self._known[key]

    def _add_name(self, name: str) -> None:
        token = self._add("NAMA", name)
        for part in name.split():  # nama depan/belakang yang muncul sendiri
            if len(part) >= 3 and part.lower() not in {"bin", "binti", "muhammad", "moh"} and token:
                self._add("NAMA", part, alias_of=token)

    def learn(self, text: str, fields: dict, features: list[Feature]) -> None:
        """Kumpulkan nilai sensitif dari satu CV."""
        for f in features:
            if f.sensitive:
                for value in fields.get(f.name, []):
                    if f.name == "nama":
                        self._add_name(value)
                    else:
                        self._add(f.name.upper(), value)
        for kind, pattern in PATTERNS:
            for m in re.finditer(pattern, text, re.I):
                self._add(kind, m.group(0))
        lines = clean_lines(text)
        # label yang dipelajari dari template untuk fitur sensitif, apa pun bunyinya
        sensitive = {f.name for f in features if f.sensitive}
        learned = {label: name for t in db.list_templates()
                   for label, name in (t["profile"] or {}).get("labels", {}).items() if name in sensitive}
        for line in lines:
            label, rest = split_label(line)
            if rest and (name := learned.get(label)):
                self._add_name(rest) if name == "nama" else self._add(name.upper(), rest)
            for kind, label in LABELS.items():
                if m := re.match(rf"(?:{label})\s*[:=]\s*(.+)", line, re.I):
                    self._add_name(m.group(1)) if kind == "NAMA" else self._add(kind, m.group(1))
        # cadangan bila nama tidak terekstrak: baris pertama yang mirip nama
        for line in lines[:3] if "NAMA" not in self._count else []:
            if re.fullmatch(r"[A-Za-z .,'-]{3,60}", line) and 2 <= len(line.split()) <= 5 \
                    and line.lower() not in NOT_NAMES | COMMON_HEADERS:
                self._add_name(line)
                break

    def mask(self, text: str) -> str:
        for kind, pattern in PATTERNS:
            text = re.sub(pattern, lambda m: self._add(kind, m.group(0)) or m.group(0), text, flags=re.I)
        if not self._known:
            return text
        keys = sorted(self._known, key=len, reverse=True)
        pattern = "|".join(rf"(?<!\w){re.escape(k)}(?!\w)" for k in keys)
        return re.sub(pattern, lambda m: self._known[m.group(0).lower()], text, flags=re.I)

    def mask_fields(self, fields: dict) -> dict:
        return {k: [self.mask(v) for v in values] for k, values in fields.items()}

    def unmask(self, text: str) -> str:
        for token, value in self.mapping.items():
            text = text.replace(token, value)
        return text


def masked_record(text: str, fields: dict, features: list[Feature], filename: str) -> tuple[str, dict, str]:
    """(teks, fields, nama file) yang sudah disamarkan untuk satu CV."""
    a = Anonymizer()
    a.learn(text, fields, features)
    ext = filename.rsplit(".", 1)[-1] if "." in filename else "txt"
    return a.mask(text), a.mask_fields(fields), f"cv.{ext}"  # nama file sering berisi nama orang
