"""Security guard tests for upload size/zip-bomb protection, row bounds, PII masking, and rate limits."""

from __future__ import annotations

import gzip
import io
import zipfile

import pandas as pd
import pytest

from src.data import upload_security
from src.data.upload_security import (
    MAX_UPLOAD_BYTES,
    check_rate_limit,
    read_uploaded_table_safely,
    redact_pii,
)


def test_rejects_oversized_upload() -> None:
    buf = io.BytesIO(b"review_text\ngood\n")
    with pytest.raises(ValueError, match="Maximum allowed size"):
        read_uploaded_table_safely(buf, "huge.csv", size_bytes=MAX_UPLOAD_BYTES + 1)


def test_rejects_zip_without_csv_and_zip_bomb_expansion(monkeypatch) -> None:
    bad_zip = io.BytesIO()
    with zipfile.ZipFile(bad_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("readme.txt", b"hello")
    bad_zip.seek(0)
    with pytest.raises(ValueError, match="No .csv file"):
        read_uploaded_table_safely(bad_zip, "no_csv.zip", size_bytes=len(bad_zip.getvalue()))

    # Tighten decompressed byte cap to test zip-bomb & gzip-bomb streaming checks without large RAM.
    monkeypatch.setattr(upload_security, "MAX_DECOMPRESSED_BYTES", 1024)

    bomb_zip = io.BytesIO()
    with zipfile.ZipFile(bomb_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("bomb.csv", b"review_text\n" + (b"good quality item\n" * 200))
    bomb_zip.seek(0)
    with pytest.raises(ValueError, match="safety limit"):
        read_uploaded_table_safely(bomb_zip, "bomb.zip", size_bytes=len(bomb_zip.getvalue()))

    bomb_gz = io.BytesIO(gzip.compress(b"review_text\n" + (b"good quality item\n" * 200)))
    bomb_gz.seek(0)
    with pytest.raises(ValueError, match="safety limit"):
        read_uploaded_table_safely(bomb_gz, "bomb.csv.gz", size_bytes=len(bomb_gz.getvalue()))


def test_bounded_row_truncation_on_csv() -> None:
    rows = "\n".join(f"Great item {i},5" for i in range(25))
    raw = f"review_text,rating\n{rows}\n".encode("utf-8")
    df, truncated = read_uploaded_table_safely(io.BytesIO(raw), "sample.csv", len(raw), max_rows=10)
    assert truncated is True
    assert len(df) == 10


def test_pii_redaction_and_ai_cooldown() -> None:
    cleaned = redact_pii("Contact me at user.name@example.com or +91 98765 43210 about order.")
    assert "user.name@example.com" not in cleaned
    assert "98765 43210" not in cleaned
    assert "[redacted-email]" in cleaned
    assert "[redacted-phone]" in cleaned

    allowed_first, rem_first = check_rate_limit(None, 100.0, cooldown_seconds=15)
    assert allowed_first and rem_first == 0

    allowed_fast, rem_fast = check_rate_limit(100.0, 105.0, cooldown_seconds=15)
    assert not allowed_fast and rem_fast == 10

    allowed_after, rem_after = check_rate_limit(100.0, 116.0, cooldown_seconds=15)
    assert allowed_after and rem_after == 0
