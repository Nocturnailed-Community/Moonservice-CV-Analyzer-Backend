import re

from ..features import Feature
from ..parsing import clean_lines

COMMON_HEADERS = {
    "profil", "profile", "summary", "ringkasan", "tentang saya", "about", "proyek", "projects",
    "organisasi", "organization", "bahasa", "languages", "kontak", "contact", "penghargaan", "awards",
    "pendidikan", "education", "pengalaman", "pengalaman kerja", "experience", "work experience",
    "skill", "skills", "keahlian", "sertifikasi", "certifications", "referensi", "hobi",
}


NOT_NAMES = {"curriculum vitae", "resume", "cv", "daftar riwayat hidup", "data diri", "data pribadi"}


def header_of(line: str, features: list[Feature]) -> str | None:
    """Kembalikan nama heading (lowercase) bila baris ini heading section."""
    key = line.lower().rstrip(" :")
    known = COMMON_HEADERS | {h.lower() for f in features for h in f.headers}
    return key if key in known else None


def sections(lines: list[str], features: list[Feature]) -> list[str]:
    """Untuk tiap baris, heading section tempat baris itu berada."""
    current, out = "", []
    for line in lines:
        current = header_of(line, features) or current
        out.append(current)
    return out


def extract(text: str, features: list[Feature]) -> dict[str, list[str]]:
    lines = clean_lines(text)
    secs = sections(lines, features)
    result: dict[str, list[str]] = {}
    for f in features:
        values: list[str] = []
        headers = {h.lower() for h in f.headers}
        if f.type == "regex" and f.regex:
            values = [m.group(0).strip() for m in re.finditer(f.regex, text)]
        elif f.type == "section":
            values = [ln for ln, s in zip(lines, secs) if s in headers and not header_of(ln, features)]
        elif f.type == "label":
            for ln in lines:
                key, sep, val = ln.partition(":")
                if sep and key.strip().lower() in headers and val.strip():
                    values.append(val.strip())
        elif f.type == "keywords":
            low = text.lower()
            values = [k for k in f.keywords if re.search(rf"(?<!\w){re.escape(k.lower())}(?!\w)", low)]
        elif f.type == "first_line":
            values = next(
                ([ln] for ln in lines[:8]
                 if re.fullmatch(r"[A-Za-z .,'-]{3,60}", ln) and not header_of(ln, features)
                 and ln.lower() not in NOT_NAMES),
                [],
            )
        result[f.name] = list(dict.fromkeys(values))
    return result
