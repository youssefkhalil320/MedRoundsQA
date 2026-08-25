import json
from pathlib import Path
from typing import Any, Dict, List

from . import DATASET_ID


def load_reports(source: str) -> List[Dict[str, Any]]:
    if source.lower() in {"hf", "huggingface", DATASET_ID.lower()}:
        try:
            from huggingface_hub import hf_hub_download
        except ImportError as exc:
            raise RuntimeError("Install the dependencies with: pip install -r requirements.txt") from exc
        # Read the canonical JSON directly. Some clinical fields legitimately mix
        # scalar and list values, which older Arrow inference rejects.
        downloaded = hf_hub_download(
            repo_id=DATASET_ID,
            repo_type="dataset",
            filename="data/medroundsqa_merged_1387_gpt-4o.json",
        )
        with Path(downloaded).open(encoding="utf-8") as handle:
            rows = json.load(handle)
    else:
        with Path(source).open(encoding="utf-8") as handle:
            rows = json.load(handle)

    if not isinstance(rows, list):
        raise ValueError("The input must be a JSON array.")
    for index, row in enumerate(rows):
        if not isinstance(row, dict) or "id" not in row or not isinstance(row.get("record"), dict):
            raise ValueError(f"Row {index} must contain 'id' and an object-valued 'record'.")
    return rows


def public_record(record: Dict[str, Any]) -> Dict[str, Any]:
    """Remove evaluator-only labels before any model sees a record."""
    return {key: value for key, value in record.items() if key != "ground_truth_diagnosis"}


def save_json(path: str, value: Any) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    temporary.replace(destination)
