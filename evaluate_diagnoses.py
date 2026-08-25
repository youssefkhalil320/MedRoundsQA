#!/usr/bin/env python3
import argparse
import json
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

from dotenv import load_dotenv

from medroundsqa.backends import create_backend
from medroundsqa.data import public_record, save_json
from medroundsqa.prompts import JUDGE_PROMPT


def wilson_interval(correct: int, total: int, z: float = 1.96) -> Tuple[float, float]:
    if total == 0:
        return 0.0, 0.0
    p = correct / total
    denominator = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    margin = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return center - margin, center + margin


def grouped_accuracy(rows: List[Dict[str, Any]], field: str) -> Dict[str, Dict[str, Any]]:
    groups: Dict[str, List[Dict[str, Any]]] = {}
    for row in rows:
        if row.get(field) not in (None, ""):
            groups.setdefault(str(row[field]), []).append(row)
    output = {}
    for name, members in sorted(groups.items()):
        correct = sum(item["verdict"] == "correct" for item in members)
        output[name] = {"correct": correct, "total": len(members), "accuracy": correct / len(members)}
    return output


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Score generated diagnoses with an LLM judge.")
    parser.add_argument("--input", required=True, help="Output from generate_dialogues.py or run_single_turn.py.")
    parser.add_argument("--output", required=True)
    parser.add_argument("--judge-model", default="openai:gpt-4o-2024-08-06")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-output-tokens", type=int, default=8)
    parser.add_argument("--count", type=int)
    args = parser.parse_args()

    rows = json.loads(Path(args.input).read_text(encoding="utf-8"))
    if not isinstance(rows, list):
        raise SystemExit("Input must be a JSON array.")
    if args.count is not None:
        rows = rows[: max(0, args.count)]
    judge = create_backend(args.judge_model)
    evaluations: List[Dict[str, Any]] = []

    for position, row in enumerate(rows, 1):
        record = row.get("input_record", {})
        ground_truth = record.get("ground_truth_diagnosis")
        answer = row.get("result", {}).get("provisional_diagnosis", "")
        error = None
        verdict = "incorrect"
        raw_verdict = ""
        if not ground_truth:
            error = "missing ground_truth_diagnosis"
        elif not answer:
            error = "missing provisional_diagnosis"
        else:
            prompt = JUDGE_PROMPT.format(
                question=json.dumps(public_record(record), ensure_ascii=False),
                model_answer=answer,
                ground_truth=ground_truth,
            )
            try:
                raw_verdict = judge.generate(
                    [{"role": "user", "content": prompt}],
                    args.temperature,
                    1.0,
                    args.max_output_tokens,
                ).strip().lower()
                match = re.search(r"\b(correct|incorrect)\b", raw_verdict)
                verdict = match.group(1) if match else "incorrect"
                if match is None:
                    error = "unparseable judge response"
            except Exception as exc:
                error = f"judge error: {exc}"
        evaluations.append({
            "row_index": row.get("row_index"),
            "id": row.get("id"),
            "specialty": row.get("specialty"),
            "difficulty_level": row.get("difficulty_level"),
            "source": row.get("source"),
            "model_answer": answer,
            "ground_truth": ground_truth,
            "verdict": verdict,
            "judge_response": raw_verdict,
            "error": error,
        })
        print(f"[{position}/{len(rows)}] id={row.get('id')} {verdict}")

    correct = sum(item["verdict"] == "correct" for item in evaluations)
    total = len(evaluations)
    low, high = wilson_interval(correct, total)
    summary = {
        "judge_model": args.judge_model,
        "correct": correct,
        "total": total,
        "accuracy": correct / total if total else 0.0,
        "accuracy_95ci_wilson": [low, high],
        "judge_errors": sum(item["error"] is not None for item in evaluations),
        "by_specialty": grouped_accuracy(evaluations, "specialty"),
        "by_difficulty": grouped_accuracy(evaluations, "difficulty_level"),
        "by_source": grouped_accuracy(evaluations, "source"),
    }
    save_json(args.output, {"summary": summary, "evaluations": evaluations})
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
