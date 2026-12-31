import io
import re

from docx import Document
from pypdf import PdfReader


def extract_text(filename: str, content: bytes) -> str:
    ext = filename.lower().rsplit(".", 1)[-1]
    if ext == "pdf":
        text = "\n".join(p.extract_text() or "" for p in PdfReader(io.BytesIO(content)).pages)
    elif ext == "docx":
        doc = Document(io.BytesIO(content))
        parts = [p.text for p in doc.paragraphs]
        for table in doc.tables:
            for row in table.rows:
                # sel gabungan muncul berulang, buang duplikatnya
                parts.extend(dict.fromkeys(c.text for c in row.cells))
        text = "\n".join(parts)
    elif ext in ("txt", "md"):
        text = content.decode("utf-8", errors="replace")
    else:
        raise ValueError("Format tidak didukung. Gunakan PDF, DOCX, TXT, atau MD.")
    return text.strip()


def clean_lines(text: str) -> list[str]:
    lines = (re.sub(r"\s+", " ", ln).strip(" •-*\t") for ln in text.splitlines())
    return [ln for ln in lines if ln]
