"""Wspólny podział korpusu na chunki z provenance (plik, linie).

Vendorowane z kb-rag (kb_search.py) — oba retrievale (BM25 i embeddingi)
muszą tnąć IDENTYCZNIE, inaczej porównanie jest nieuczciwe. Pure stdlib.
"""
import os
import re
import unicodedata

DEFAULT_EXTS = {".md", ".txt"}
SKIP_DIRS = {".git", "node_modules", "__pycache__", ".venv", "venv", "reports"}
CHUNK_MAX_LINES = 50
CHUNK_MAX_WORDS = 450
WORD_RE = re.compile(r"\w+", re.UNICODE)


def tokenize(text):
    text = unicodedata.normalize("NFC", text.lower())
    return [t for t in WORD_RE.findall(text) if len(t) >= 2]


def collect_files(folder, exts=DEFAULT_EXTS):
    files = {}
    for root, dirs, names in os.walk(folder):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS and not d.startswith(".")]
        for name in names:
            if name.startswith(".") or os.path.splitext(name)[1].lower() not in exts:
                continue
            path = os.path.join(root, name)
            files[os.path.relpath(path, folder)] = os.path.getmtime(path)
    return files


def chunk_file(folder, relpath):
    """Zwraca [(start_line, end_line, text)] — linie 1-based, inkluzywne."""
    path = os.path.join(folder, relpath)
    with open(path, encoding="utf-8", errors="replace") as f:
        lines = f.read().splitlines()
    chunks = []
    buf, buf_words, start = [], 0, 1
    for i, line in enumerate(lines, start=1):
        is_heading = line.startswith("#")
        if buf and (is_heading or len(buf) >= CHUNK_MAX_LINES or buf_words >= CHUNK_MAX_WORDS):
            text = "\n".join(buf).strip()
            if text:
                chunks.append((start, i - 1, text))
            buf, buf_words, start = [], 0, i
        buf.append(line)
        buf_words += len(line.split())
    text = "\n".join(buf).strip()
    if text:
        chunks.append((start, len(lines), text))
    return chunks


def chunk_corpus(folder, exts=DEFAULT_EXTS):
    """Wspólna lista chunków: [{"file","start","end","text"}, ...]."""
    out = []
    for relpath in sorted(collect_files(folder, exts)):
        for start, end, text in chunk_file(folder, relpath):
            out.append({"file": relpath, "start": start, "end": end, "text": text})
    return out
