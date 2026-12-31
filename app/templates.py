"""Belajar tata letak template CV dari contoh yang sudah dikoreksi.

Yang dipelajari: heading mana berisi fitur apa, label "X: isi" mana berisi fitur apa,
dan kumpulan heading/label khas template (untuk deteksi otomatis). Bisa jalan dari 1-2 contoh.
"""
import re
from collections import Counter

from .features import Feature
from .extractors import rules
from .parsing import clean_lines


def _norm(s: str) -> str:
    return re.sub(r"\W+", " ", s.lower()).strip()


def split_label(line: str) -> tuple[str, str]:
    m = re.match(r"([A-Za-z][A-Za-z .,/]{1,30}?)\s*[:=]\s*(.*)", line)
    return (_norm(m.group(1)), m.group(2).strip()) if m else ("", "")


def heading_like(line: str) -> bool:
    return len(line.split()) <= 4 and not any(c.isdigit() or c in "@,|=" for c in line) \
        and not split_label(line)[1]


def learn(samples: list[tuple[str, dict]], features: list[Feature]) -> dict:
    """samples: [(teks CV, fields yang benar)]."""
    headings: dict[str, Counter] = {}
    labels: dict[str, Counter] = {}
    marks: Counter = Counter()
    targets = [f.name for f in features if f.type in ("section", "label", "first_line")]
    for text, fields in samples:
        lines = clean_lines(text)
        values = {_norm(v) for name in targets for v in fields.get(name, [])}
        present = set()
        for line in lines:
            label, rest = split_label(line)
            if label:
                present.add(label)
            elif heading_like(line) and _norm(line) not in values:
                present.add(_norm(line))
        marks.update(present)
        for name in targets:
            for value in map(_norm, fields.get(name, [])):
                if not value:
                    continue
                for i, line in enumerate(lines):
                    if f" {value} " not in f" {_norm(line)} ":
                        continue
                    label, rest = split_label(line)
                    if label and value in _norm(rest):
                        labels.setdefault(label, Counter())[name] += 1
                    else:
                        above = next((_norm(h) for h in reversed(lines[:i])
                                      if heading_like(h) and _norm(h) not in values), None)
                        if above:
                            headings.setdefault(above, Counter())[name] += 1
                    break
    half = max(1, (len(samples) + 1) // 2)
    return {
        "samples": len(samples),
        "headings": {h: c.most_common(1)[0][0] for h, c in headings.items()},
        "labels": {k: c.most_common(1)[0][0] for k, c in labels.items()},
        "signature": sorted(m for m, n in marks.items() if n >= half),
    }


def match_score(text: str, profile: dict) -> float:
    """Porsi ciri template yang muncul di CV (0-1)."""
    signature = set(profile.get("signature", []))
    if len(signature) < 2:
        return 0.0
    found = set()
    for line in clean_lines(text):
        label, _ = split_label(line)
        found.add(label or _norm(line))
    return len(signature & found) / len(signature)


def apply(text: str, profile: dict, features: list[Feature], result: dict) -> dict:
    wanted = {f.name for f in features}
    boundaries = set(profile["signature"]) | {_norm(h) for h in rules.COMMON_HEADERS}
    found: dict[str, list[str]] = {}
    current = None
    for line in clean_lines(text):
        label, rest = split_label(line)
        key = _norm(line)
        if key in profile["headings"]:
            current = profile["headings"][key]
        elif label in profile["labels"]:
            if rest:
                found.setdefault(profile["labels"][label], []).append(rest)
        elif key in boundaries or label:
            current = None
        elif current:
            found.setdefault(current, []).append(line)
    for name, values in found.items():
        if name in wanted:
            result[name] = list(dict.fromkeys(values[:1] if name == "nama" else values))
    return result
