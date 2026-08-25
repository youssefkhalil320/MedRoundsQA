#!/usr/bin/env python3
import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

from dotenv import load_dotenv

from medroundsqa.backends import create_backend
from medroundsqa.data import load_reports, public_record, save_json


PROMPT = """You are a medical doctor. Review the clinical record and return only the
single most likely diagnosis, without explanation.\n\nClinical record:\n{record}"""


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Run the single-turn diagnostic baseline.")
    parser.add_argument("--input", default="hf")
    parser.add_argument("--output", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--temperature", type=float, default=0.5)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--max-output-tokens", type=int, default=256)
    parser.add_argument("--count", type=int)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    rows = load_reports(args.input)
    stop = None if args.count is None else args.start + args.count
    selected = list(enumerate(rows))[args.start:stop]
    backend = create_backend(args.model)
    outputs: List[Dict[str, Any]] = []
    if Path(args.output).exists() and not args.overwrite:
        outputs = json.loads(Path(args.output).read_text(encoding="utf-8"))
    completed = {item["row_index"] for item in outputs if "row_index" in item}

    for position, (row_index, row) in enumerate(selected, 1):
        if row_index in completed:
            continue
        visible = public_record(row["record"])
        prompt = PROMPT.format(record=json.dumps(visible, ensure_ascii=False))
        answer = backend.generate([{"role": "user", "content": prompt}], args.temperature, args.top_p, args.max_output_tokens)
        outputs.append({
            "row_index": row_index,
            "id": row["id"],
            "specialty": row.get("specialty"),
            "difficulty_level": row.get("difficulty_level"),
            "source": row.get("source"),
            "input_record": row["record"],
            "protocol": "single_turn",
            "result": {
                "provisional_diagnosis": answer,
                "models": {"doctor_model": args.model, "temperature": args.temperature, "top_p": args.top_p},
            },
        })
        save_json(args.output, outputs)
        print(f"[{position}/{len(selected)}] row={row_index} id={row['id']}")


if __name__ == "__main__":
    main()
