"""Uploaded documents (claim evidence, KYC documents): one set of rules for every service.

A document arrives as pasted text or as a base64 file (PDF with a text layer, or UTF-8 text).
Scanned images are refused with a clear message: there is no OCR.
"""
from __future__ import annotations

import base64
import binascii
import hashlib
import io

from fastapi import HTTPException
from pydantic import BaseModel, Field

MAX_DOCUMENT_CHARS = 50_000
MAX_BASE64_CHARS = 7_000_000      # ~5 MB file
MIN_TEXT_CHARS = 20


class DocumentBody(BaseModel):
    filename: str = Field(min_length=1, max_length=200)
    text: str | None = Field(default=None, max_length=MAX_DOCUMENT_CHARS, description="Document text (pasted, or read from a .txt/.md file)")
    content_base64: str | None = Field(default=None, max_length=MAX_BASE64_CHARS, description="A PDF or UTF-8 text file, base64-encoded (max ~5 MB)")


def extract_text(filename: str, content_base64: str) -> str:
    """Text from an uploaded file. PDFs need a text layer; scanned images are not OCR'd."""
    try:
        raw = base64.b64decode(content_base64, validate=True)
    except (binascii.Error, ValueError):
        raise HTTPException(422, "content_base64 is not valid base64")
    if filename.lower().endswith(".pdf") or raw[:5] == b"%PDF-":
        try:
            from pypdf import PdfReader
        except ImportError:
            raise HTTPException(415, "PDF support needs the 'pypdf' package (pip install -r requirements.txt)")
        try:
            reader = PdfReader(io.BytesIO(raw))
            return "\n".join((page.extract_text() or "") for page in reader.pages[:50])
        except Exception:
            raise HTTPException(422, "could not read this PDF")
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        raise HTTPException(415, "only PDF and UTF-8 text files are supported")


def document_text(body: DocumentBody) -> str:
    """Validated, cleaned text of an upload (exactly one of text / content_base64)."""
    if (body.text is None) == (body.content_base64 is None):
        raise HTTPException(422, "send exactly one of 'text' or 'content_base64'")
    text = body.text if body.text is not None else extract_text(body.filename, body.content_base64)
    text = text.replace("\x00", "").strip()[:MAX_DOCUMENT_CHARS]
    if len(text) < MIN_TEXT_CHARS:
        raise HTTPException(422, "no readable text found (scanned PDFs are not supported; paste the text instead)")
    return text


def fingerprint(text: str) -> str:
    return hashlib.sha256(" ".join(text.split()).lower().encode()).hexdigest()
