"""Tanpa training: heading dan baris dicocokkan ke fitur lewat kemiripan embedding."""
from .. import config, encoder
from ..features import Feature
from ..parsing import clean_lines
from . import rules


def extract(text: str, features: list[Feature]) -> dict[str, list[str]]:
    result = rules.extract(text, features)  # regex, keywords, nama
    targets = [f for f in features if f.type == "section"]
    lines = clean_lines(text)
    if not targets or not lines:
        return result

    phrases, owners = [], []
    for f in targets:
        for p in [f.name.replace("_", " "), *f.headers, *([f.description] if f.description else []), *f.examples]:
            phrases.append(p); owners.append(f.name)
    sims = encoder.encode(lines) @ encoder.encode(phrases).T

    found: dict[str, list[str]] = {f.name: [] for f in targets}
    exact = {h.lower(): f.name for f in targets for h in f.headers}
    current = None  # None = belum ketemu heading, "" = heading bukan fitur yang dicari
    for i, line in enumerate(lines):
        best = int(sims[i].argmax())
        key = rules.header_of(line, features)
        if key:
            current = exact.get(key, "")
        elif len(line.split()) <= 4 and not any(c.isdigit() for c in line) and sims[i, best] >= config.HEADER_THRESHOLD:
            current = owners[best]  # heading tidak baku
        elif current:
            found[current].append(line)
        elif current is None and sims[i, best] >= config.LINE_THRESHOLD:
            found[owners[best]].append(line)
    for name, values in found.items():
        result[name] = list(dict.fromkeys(values))
    return result
