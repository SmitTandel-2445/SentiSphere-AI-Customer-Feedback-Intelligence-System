"""Dataset discovery and safe CSV loading utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from config.settings import RAW_DATA_DIR

DEFAULT_ENCODINGS: Tuple[str, ...] = ("utf-8", "utf-8-sig", "latin-1", "cp1252")


def find_raw_dataset_files(raw_dir: Optional[Path] = None) -> List[Path]:
    """Recursively locate CSV files under the raw data directory, sorted largest-first."""
    target_dir = raw_dir or RAW_DATA_DIR
    if not target_dir.exists():
        return []
    files = [p for p in target_dir.rglob("*.csv") if p.is_file()]
    return sorted(files, key=lambda p: p.stat().st_size, reverse=True)


def load_raw_dataset(
    csv_path: Optional[Path] = None,
    encodings: Tuple[str, ...] = DEFAULT_ENCODINGS,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Load the raw dataset CSV without modifying it, returning DataFrame and load metadata."""
    if csv_path is None:
        discovered = find_raw_dataset_files()
        if not discovered:
            raise FileNotFoundError(
                f"No CSV files found under raw data directory: {RAW_DATA_DIR}"
            )
        csv_path = discovered[0]

    if not csv_path.exists() or not csv_path.is_file():
        raise FileNotFoundError(f"Dataset file does not exist: {csv_path}")

    last_error: Optional[Exception] = None
    for encoding in encodings:
        try:
            df = pd.read_csv(csv_path, encoding=encoding, low_memory=False)
            metadata: Dict[str, Any] = {
                "file_path": str(csv_path),
                "file_name": csv_path.name,
                "file_size_bytes": csv_path.stat().st_size,
                "file_size_mb": round(csv_path.stat().st_size / (1024 * 1024), 2),
                "encoding": encoding,
                "rows": int(df.shape[0]),
                "columns": int(df.shape[1]),
            }
            return df, metadata
        except UnicodeDecodeError as exc:
            last_error = exc

    raise ValueError(
        f"Failed to decode {csv_path} using encodings {encodings}: {last_error}"
    )
