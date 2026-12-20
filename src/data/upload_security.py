"""Lightweight upload, memory, PII, and rate-limit protections for public demo deployment."""

from __future__ import annotations

import gzip
import io
import re
import zipfile
from typing import BinaryIO, Optional, Tuple

import pandas as pd

MAX_UPLOAD_MB = 50
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024
MAX_DECOMPRESSED_BYTES = 100 * 1024 * 1024
MAX_UPLOAD_ROWS = 100_000
AI_COOLDOWN_SECONDS = 15

_EMAIL_PII_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]{2,}\b")
_PHONE_PII_RE = re.compile(r"(?<!\d)(?:\+?\d[\d\s\-().]{8,16}\d)(?!\d)")


def _read_bounded_stream(stream: BinaryIO, max_bytes: int) -> bytes:
    """Read up to max_bytes + 1 from a binary stream, raising ValueError if exceeded."""
    chunks = []
    total = 0
    chunk_size = 256 * 1024
    while True:
        chunk = stream.read(chunk_size)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            limit_mb = round(max_bytes / (1024 * 1024))
            raise ValueError(
                f"Decompressed file exceeds the {limit_mb} MB safety limit for this public demo."
            )
        chunks.append(chunk)
    return b"".join(chunks)


def _extract_safe_csv_bytes(file_obj: BinaryIO, filename: str, size_bytes: int) -> bytes:
    """Validate upload size and safely extract CSV bytes from .csv, .zip, or .gz uploads."""
    if size_bytes > MAX_UPLOAD_BYTES:
        raise ValueError(
            f"Uploaded file is too large ({size_bytes / (1024 * 1024):.1f} MB). "
            f"Maximum allowed size is {MAX_UPLOAD_MB} MB."
        )

    lower_name = filename.lower()
    if hasattr(file_obj, "seek"):
        file_obj.seek(0)

    if lower_name.endswith(".zip"):
        raw_bytes = file_obj.read(MAX_UPLOAD_BYTES + 1)
        if len(raw_bytes) > MAX_UPLOAD_BYTES:
            raise ValueError(f"ZIP archive exceeds the {MAX_UPLOAD_MB} MB upload limit.")
        with zipfile.ZipFile(io.BytesIO(raw_bytes), "r") as zf:
            csv_infos = [
                info
                for info in zf.infolist()
                if not info.is_dir() and info.filename.lower().endswith(".csv")
            ]
            if not csv_infos:
                raise ValueError("No .csv file found inside the uploaded ZIP archive.")
            target = csv_infos[0]
            if target.file_size > MAX_DECOMPRESSED_BYTES:
                limit_mb = round(MAX_DECOMPRESSED_BYTES / (1024 * 1024))
                raise ValueError(
                    f"Archive entry '{target.filename}' expands past the {limit_mb} MB safety limit."
                )
            with zf.open(target, "r") as member:
                return _read_bounded_stream(member, MAX_DECOMPRESSED_BYTES)

    if lower_name.endswith(".gz"):
        with gzip.GzipFile(fileobj=file_obj, mode="rb") as gz:
            return _read_bounded_stream(gz, MAX_DECOMPRESSED_BYTES)

    return _read_bounded_stream(file_obj, MAX_DECOMPRESSED_BYTES)


def read_uploaded_table_safely(
    file_obj: BinaryIO,
    filename: str,
    size_bytes: int,
    max_rows: int = MAX_UPLOAD_ROWS,
) -> Tuple[pd.DataFrame, bool]:
    """Safely read an uploaded CSV/ZIP/GZ file with size, zip-bomb, and row bounds.

    Returns (dataframe, was_truncated).
    """
    csv_bytes = _extract_safe_csv_bytes(file_obj, filename=filename, size_bytes=size_bytes)
    try:
        df = pd.read_csv(io.BytesIO(csv_bytes), nrows=max_rows + 1, low_memory=False)
    except UnicodeDecodeError:
        df = pd.read_csv(
            io.BytesIO(csv_bytes),
            nrows=max_rows + 1,
            encoding="latin-1",
            low_memory=False,
        )

    was_truncated = len(df) > max_rows
    if was_truncated:
        df = df.iloc[:max_rows].copy()
    return df, was_truncated


def redact_pii(text: object) -> str:
    """Mask email addresses and phone-like numbers in uploaded display review text."""
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return ""
    value = str(text)
    if "@" in value:
        value = _EMAIL_PII_RE.sub("[redacted-email]", value)
    if any(ch.isdigit() for ch in value):
        value = _PHONE_PII_RE.sub("[redacted-phone]", value)
    return value


def check_rate_limit(
    last_trigger_ts: Optional[float],
    now_ts: float,
    cooldown_seconds: int = AI_COOLDOWN_SECONDS,
) -> Tuple[bool, int]:
    """Return (is_allowed, seconds_remaining) for cooldown-protected actions."""
    if last_trigger_ts is None:
        return True, 0
    elapsed = now_ts - float(last_trigger_ts)
    if elapsed >= cooldown_seconds:
        return True, 0
    remaining = max(1, int(round(cooldown_seconds - elapsed)))
    return False, remaining
