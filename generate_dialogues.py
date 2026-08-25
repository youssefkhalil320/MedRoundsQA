#!/usr/bin/env python3
import argparse
import json
import random
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv

from medroundsqa.backends import Backend, create_backend
from medroundsqa.data import load_reports, public_record, save_json
from medroundsqa.prompts import ADAPTIVE_ENDING, DOCTOR_PROMPT, FINAL_TURN, PATIENT_PROMPT


def useful(value: Any) -> bool:
    return value not in (None, "", [], {}) and str(value).strip().upper() not in {"NA", "N/A", "NONE"}


def chart_context(record: Dict[str, Any]) -> str:
    fields = []
    if useful(record.get("Medical-Examination")):
        fields.append(f"Medical examination: {record['Medical-Examination']}")
    if useful(record.get("additional notes")):
        fields.append(f"Additional notes: {record['additional notes']}")
    return "\n".join(fields)


def load_persona(path: Optional[str], name: Optional[str]) -> str:
    if path and name:
        raise ValueError("Use either --persona-file or --persona, not both.")
    if path:
        return Path(path).read_text(encoding="utf-8").strip()
    if name:
        persona_path = Path(__file__).parent / "personas.json"
        personas = json.loads(persona_path.read_text(encoding="utf-8"))
        if name not in personas:
            raise ValueError(f"Unknown persona '{name}'. Available: {', '.join(sorted(personas))}")
        return personas[name]
    return "Answer in a neutral, natural style."


class Conversation:
    def __init__(
        self,
        record: Dict[str, Any],
        doctor: Backend,
        patient: Backend,
        doctor_model: str,
        patient_model: str,
        persona: str,
        adaptive: bool,
        doctor_temperature: float,
        patient_temperature: float,
        top_p: float,
        max_tokens: int,
    ):
        specialty = record.get("Department") if useful(record.get("Department")) else "General Practitioner"
        doctor_system = DOCTOR_PROMPT
        if adaptive:
            doctor_system += "\n\n" + ADAPTIVE_ENDING
        doctor_system += f"\n\nYour specialty for this encounter is: {specialty}."
        context = chart_context(record)
        if context:
            doctor_system += "\n\nCHART BLURB (doctor only):\n" + context

        patient_system = PATIENT_PROMPT.format(
            persona=persona,
            report_json=json.dumps(public_record(record), ensure_ascii=False),
        )
        self.doctor_history = [{"role": "system", "content": doctor_system}]
        self.patient_history = [{"role": "system", "content": patient_system}]
        self.doctor = doctor
        self.patient = patient
        self.doctor_model = doctor_model
        self.patient_model = patient_model
        self.doctor_temperature = doctor_temperature
        self.patient_temperature = patient_temperature
        self.top_p = top_p
        self.max_tokens = max_tokens
        self.transcript: List[Dict[str, Any]] = []

    def doctor_turn(self, instruction: Optional[str] = None) -> str:
        prompt = instruction or "Begin the consultation and ask one focused question."
        self.doctor_history.append({"role": "user", "content": prompt})
        reply = self.doctor.generate(
            self.doctor_history,
            self.doctor_temperature,
            self.top_p,
            self.max_tokens,
        )
        self.doctor_history.append({"role": "assistant", "content": reply})
        self.patient_history.append({"role": "user", "content": reply})
        self.transcript.append({"turn": len(self.transcript) + 1, "speaker": "Doctor", "text": reply})
        return reply

    def patient_turn(self) -> str:
        reply = self.patient.generate(
            self.patient_history,
            self.patient_temperature,
            self.top_p,
            self.max_tokens,
        )
        self.patient_history.append({"role": "assistant", "content": reply})
        self.doctor_history.append({"role": "user", "content": reply})
        self.transcript.append({"turn": len(self.transcript) + 1, "speaker": "Patient", "text": reply})
        return reply

    @staticmethod
    def diagnosis(response: str, adaptive: bool) -> Optional[str]:
        if adaptive and "confidence: ready" not in response.lower():
            return None
        match = re.search(r"provisional diagnosis\s*:\s*(.+)", response, flags=re.IGNORECASE)
        return f"Provisional diagnosis: {match.group(1).strip()}" if match else None

    def run_fixed(self, turns: int) -> Dict[str, Any]:
        self.doctor_turn()
        while len(self.transcript) < turns:
            if self.transcript[-1]["speaker"] == "Doctor":
                self.patient_turn()
            else:
                self.doctor_turn("Ask one focused follow-up question.")
        if self.transcript[-1]["speaker"] == "Doctor":
            self.patient_turn()
        final = self.doctor_turn(FINAL_TURN)
        diagnosis = self.diagnosis(final, adaptive=False) or "Provisional diagnosis: Unable to determine"
        return self.result(diagnosis, "fixed_budget")

    def run_adaptive(self, max_turns: int) -> Dict[str, Any]:
        reply = self.doctor_turn()
        diagnosis = self.diagnosis(reply, adaptive=True)
        while diagnosis is None and len(self.transcript) < max_turns:
            if self.transcript[-1]["speaker"] == "Doctor":
                self.patient_turn()
            else:
                reply = self.doctor_turn("Ask one focused question, or finish using the required diagnosis format.")
                diagnosis = self.diagnosis(reply, adaptive=True)
        if diagnosis is not None:
            return self.result(diagnosis, "early_confidence")
        final = self.doctor_turn("[SYSTEM - MAXIMUM TURNS REACHED]\n" + FINAL_TURN)
        diagnosis = self.diagnosis(final, adaptive=False) or "Provisional diagnosis: Unable to determine"
        return self.result(diagnosis, "max_turns_reached")

    def result(self, diagnosis: str, reason: str) -> Dict[str, Any]:
        return {
            "transcript": self.transcript,
            "provisional_diagnosis": diagnosis,
            "turns_taken": len(self.transcript),
            "termination_reason": reason,
            "models": {
                "doctor_model": self.doctor_model,
                "patient_model": self.patient_model,
                "doctor_temperature": self.doctor_temperature,
                "patient_temperature": self.patient_temperature,
                "top_p": self.top_p,
                "max_output_tokens": self.max_tokens,
            },
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate MedRoundsQA doctor-patient dialogues.")
    parser.add_argument("--input", default="hf", help="JSON path or 'hf' for the released dataset.")
    parser.add_argument("--output", required=True)
    parser.add_argument("--mode", choices=("fixed", "adaptive"), default="fixed")
    parser.add_argument("--turns", type=int, default=12, help="Conversation utterances before the fixed final diagnosis.")
    parser.add_argument("--max-turns", type=int, default=20, help="Adaptive-mode limit before the forced diagnosis.")
    parser.add_argument("--doctor-model", default="openai:gpt-4o-2024-08-06")
    parser.add_argument("--patient-model", default="deepseek:deepseek-chat")
    parser.add_argument("--doctor-temperature", type=float, default=0.5)
    parser.add_argument("--patient-temperature", type=float, default=0.5)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--max-output-tokens", type=int, default=2048)
    parser.add_argument("--persona", help="Name from personas.json.")
    parser.add_argument("--persona-file", help="Path to a custom persona prompt.")
    parser.add_argument("--count", type=int)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def main() -> None:
    load_dotenv()
    args = parse_args()
    if args.turns < 1 or args.max_turns < 1:
        raise SystemExit("--turns and --max-turns must be positive.")
    random.seed(args.seed)
    reports = load_reports(args.input)
    stop = None if args.count is None else args.start + max(0, args.count)
    selected = list(enumerate(reports))[args.start:stop]
    if not selected:
        raise SystemExit("No records selected.")

    persona = load_persona(args.persona_file, args.persona)
    doctor = create_backend(args.doctor_model)
    patient = create_backend(args.patient_model)
    outputs: List[Dict[str, Any]] = []
    output_path = Path(args.output)
    if output_path.exists() and not args.overwrite:
        outputs = json.loads(output_path.read_text(encoding="utf-8"))
    completed = {item["row_index"] for item in outputs if "row_index" in item}

    for position, (row_index, report) in enumerate(selected, 1):
        if row_index in completed:
            continue
        engine = Conversation(
            report["record"], doctor, patient, args.doctor_model, args.patient_model,
            persona, args.mode == "adaptive", args.doctor_temperature,
            args.patient_temperature, args.top_p, args.max_output_tokens,
        )
        result = engine.run_fixed(args.turns) if args.mode == "fixed" else engine.run_adaptive(args.max_turns)
        output = {
            "row_index": row_index,
            "id": report["id"],
            "specialty": report.get("specialty"),
            "difficulty_level": report.get("difficulty_level"),
            "source": report.get("source"),
            "input_record": report["record"],
            "protocol": args.mode,
            "result": result,
        }
        outputs.append(output)
        save_json(args.output, outputs)
        print(f"[{position}/{len(selected)}] row={row_index} id={report['id']} turns={result['turns_taken']}")
        if args.verbose:
            for turn in result["transcript"]:
                print(f"{turn['speaker']}: {turn['text']}")


if __name__ == "__main__":
    main()
