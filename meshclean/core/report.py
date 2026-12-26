"""Rapporto JSON."""

import json
from pathlib import Path


def for_json(value):
    """Copia adatta al rapporto: i vettori degli anelli sono migliaia di punti e restano fuori."""
    skipped = {"loop", "loop_index", "crossed_faces", "inner_faces", "flat_faces", "loop_normals", "loop_walls", "hole_frame", "fixed_seams"}
    if isinstance(value, dict):
        return {key: for_json(item) for key, item in value.items() if key not in skipped}
    if isinstance(value, list):
        return [for_json(item) for item in value]
    return value


def save_report(report: dict, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(for_json(report), indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
