from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any


def _serialise(value: Any) -> Any:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)):
        number = float(value)
        if math.isfinite(number):
            return value
    return value


def read_metrics_history(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        return list(reader)


def write_metrics_history(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)

    temp_path = path.with_name(f"{path.name}.tmp")
    with temp_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    temp_path.replace(path)


def upsert_metrics_row(path: Path, row: dict[str, Any]) -> None:
    if "epoch" not in row:
        raise ValueError("Metrics row must contain 'epoch'.")

    existing_rows = read_metrics_history(path)
    serialised_row = {key: _serialise(value) for key, value in row.items()}
    epoch_key = str(serialised_row["epoch"])

    rows_by_epoch: dict[str, dict[str, Any]] = {}
    for existing_row in existing_rows:
        existing_epoch = str(existing_row.get("epoch", "")).strip()
        if existing_epoch:
            rows_by_epoch[existing_epoch] = existing_row
    rows_by_epoch[epoch_key] = serialised_row

    def sort_key(item: tuple[str, dict[str, Any]]) -> tuple[int, str]:
        epoch, _ = item
        try:
            return int(epoch), epoch
        except ValueError:
            return 10**9, epoch

    ordered_rows = [row for _, row in sorted(rows_by_epoch.items(), key=sort_key)]
    write_metrics_history(path, ordered_rows)

