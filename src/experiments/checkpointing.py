"""Durable CSV checkpoints for interrupted local experiments."""

import csv
import hashlib
import io
import json
import os
from pathlib import Path
from uuid import uuid4


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        with temporary.open("x", encoding="utf-8") as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def save_checkpoint(output, handle, completed, elapsed):
    handle.flush()
    os.fsync(handle.fileno())
    data = output.read_bytes()
    checkpoint = {
        "completed": completed,
        "csv_bytes": len(data),
        "csv_sha256": hashlib.sha256(data).hexdigest(),
        "experiment_seconds": elapsed,
    }
    atomic_json(output.with_suffix(".checkpoint.json"), checkpoint)
    return checkpoint


def restore_checkpoint(output):
    """Validate the committed prefix before discarding any interrupted tail."""
    checkpoint = json.loads(output.with_suffix(".checkpoint.json").read_text())
    data = output.read_bytes()
    size = checkpoint["csv_bytes"]
    prefix = data[:size]
    if len(prefix) != size or hashlib.sha256(prefix).hexdigest() != checkpoint["csv_sha256"]:
        raise ValueError("CSV checkpoint mismatch; completed data has changed")
    reader = csv.DictReader(io.StringIO(prefix.decode("utf-8"), newline=""), strict=True)
    rows = list(reader)
    if len(rows) != checkpoint["completed"] or any(None in row or None in row.values() for row in rows):
        raise ValueError("CSV checkpoint contains incomplete rows")
    return rows, reader.fieldnames, checkpoint


def truncate_uncommitted_tail(output, checkpoint):
    # Call only after configuration, dataset and completed rows are validated.
    with output.open("r+b") as handle:
        handle.truncate(checkpoint["csv_bytes"])
        handle.flush()
        os.fsync(handle.fileno())
