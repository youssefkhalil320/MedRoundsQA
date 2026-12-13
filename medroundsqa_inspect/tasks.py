"""MedRoundsQA tasks for Inspect.

MedRoundsQA: A Persona and Difficulty Aware Evaluation for Multi-Turn Medical
Consultations (https://arxiv.org/abs/2609.12851).

Two tasks share one dataset and one judge:

- ``medroundsqa_single_turn``: the model reads the full structured record and
  names the most likely diagnosis (Dx(ST) in the paper).
- ``medroundsqa_multi_turn``: the model is the doctor in a consultation with a
  simulated patient who answers from the record, then gives a provisional
  diagnosis (Dx(MT) in the paper).

Both are scored by an LLM judge with the paper's prompt.
"""

import json
import re
from pathlib import Path
from typing import Any, Literal

from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.model import (
    ChatMessage,
    ChatMessageAssistant,
    ChatMessageSystem,
    ChatMessageUser,
    GenerateConfig,
    get_model,
)
from inspect_ai.scorer import (
    CORRECT,
    INCORRECT,
    Score,
    Scorer,
    Target,
    accuracy,
    scorer,
    stderr,
)
from inspect_ai.solver import Generate, Solver, TaskState, generate, solver
from inspect_evals_utils import VerdictParseFailure, parse_verdict

from medroundsqa import DATASET_ID
from medroundsqa.data import public_record
from medroundsqa.prompts import (
    ADAPTIVE_ENDING,
    DOCTOR_PROMPT,
    FINAL_TURN,
    JUDGE_PROMPT,
    PATIENT_PROMPT,
)

TASK_VERSION = "1-A"

DATASET_REVISION = "2b9b65e7a027cfb5ba67da4787dd6d0f38ffaac8"
# The released merged file is these three files concatenated in this order.
# Loading them separately keeps the source of each case, and source-local ids
# overlap, so sample ids are "<source>-<id>".
SOURCE_FILES = {
    "medmcqa": "data/medmcqa_reformatted_449_gpt-4o.json",
    "medqa": "data/medqa_reformatted_292_gpt-4o.json",
    "nejm": "data/nejm_reformatted_646_gpt-4o.json",
}

# Paper, Appendix J.1 and K.1: GPT-4o judges, DeepSeek-V3 plays the patient.
DEFAULT_GRADER = "openai/gpt-4o-2024-08-06"
DEFAULT_PATIENT = "deepseek/deepseek-chat"

# Paper, Table 11: decoding for the doctor and patient models.
SAMPLING = GenerateConfig(temperature=0.5, top_p=0.9, max_tokens=2048)
# evaluate_diagnoses.py: the judge is greedy and answers in one word.
GRADER_CONFIG = GenerateConfig(temperature=0.0, max_tokens=8)
GRADER_ATTEMPTS = 3

SINGLE_TURN_PROMPT = """You are a medical doctor. Review the clinical record and return only the
single most likely diagnosis, without explanation.\n\nClinical record:\n{record}"""

OPENING = "Begin the consultation and ask one focused question."
FOLLOW_UP = "Ask one focused follow-up question."
ADAPTIVE_FOLLOW_UP = "Ask one focused question, or finish using the required diagnosis format."
MAX_TURNS_REACHED = "[SYSTEM - MAXIMUM TURNS REACHED]\n" + FINAL_TURN
NO_DIAGNOSIS = "Provisional diagnosis: Unable to determine"
NEUTRAL_PERSONA = "Answer in a neutral, natural style."

PERSONAS_FILE = Path(__file__).resolve().parents[1] / "personas.json"


@task
def medroundsqa_single_turn() -> Task:
    """Diagnose each case from its full structured record in one turn."""
    return Task(
        dataset=load_dataset(multi_turn=False),
        solver=generate(),
        scorer=diagnosis_judge(),
        config=SAMPLING,
        version=TASK_VERSION,
    )


@task
def medroundsqa_multi_turn(
    mode: Literal["adaptive", "fixed"] = "adaptive",
    max_turns: int = 20,
    turns: int = 12,
    persona: str | None = None,
) -> Task:
    """Diagnose each case by interviewing a simulated patient.

    Args:
        mode: "adaptive" lets the doctor stop once it is ready, up to
            ``max_turns`` utterances (the paper's main setting). "fixed" runs
            exactly ``turns`` utterances before asking for the diagnosis.
        max_turns: Utterance budget for adaptive mode.
        turns: Utterances before the final diagnosis in fixed mode.
        persona: A patient persona name from personas.json, such as
            "education_1_illiterate". The default is a neutral patient.
    """
    if mode not in ("adaptive", "fixed"):
        raise ValueError(f"mode must be 'adaptive' or 'fixed', not {mode!r}")
    if max_turns < 1 or turns < 1:
        raise ValueError("max_turns and turns must be positive")
    return Task(
        dataset=load_dataset(multi_turn=True, adaptive=mode == "adaptive"),
        solver=consultation(
            mode=mode,
            max_turns=max_turns,
            turns=turns,
            persona_prompt=load_persona(persona),
        ),
        scorer=diagnosis_judge(),
        config=SAMPLING,
        version=TASK_VERSION,
    )


def load_dataset(multi_turn: bool, adaptive: bool = True) -> MemoryDataset:
    from huggingface_hub import hf_hub_download

    samples = []
    for source, filename in SOURCE_FILES.items():
        path = hf_hub_download(
            repo_id=DATASET_ID,
            repo_type="dataset",
            filename=filename,
            revision=DATASET_REVISION,
        )
        rows = json.loads(Path(path).read_text(encoding="utf-8"))
        samples.extend(record_to_sample(row, source, multi_turn, adaptive) for row in rows)
    return MemoryDataset(samples=samples, name="medroundsqa", location=DATASET_ID)


def record_to_sample(
    row: dict[str, Any], source: str, multi_turn: bool, adaptive: bool = True
) -> Sample:
    record = row["record"]
    visible = public_record(record)
    record_json = json.dumps(visible, ensure_ascii=False)
    input: str | list[ChatMessage]
    if multi_turn:
        input = [
            ChatMessageSystem(content=doctor_system_prompt(record, adaptive)),
            ChatMessageUser(content=OPENING),
        ]
    else:
        input = SINGLE_TURN_PROMPT.format(record=record_json)
    return Sample(
        id=f"{source}-{row['id']}",
        input=input,
        target=str(record["ground_truth_diagnosis"]),
        metadata={
            "source": source,
            "source_id": str(row["id"]),
            "specialty": row.get("specialty"),
            "record": record_json,
        },
    )


def useful(value: Any) -> bool:
    return value not in (None, "", [], {}) and str(value).strip().upper() not in {
        "NA",
        "N/A",
        "NONE",
    }


def doctor_system_prompt(record: dict[str, Any], adaptive: bool) -> str:
    """Build the doctor's system prompt exactly as generate_dialogues.py does."""
    department = record.get("Department")
    specialty = department if useful(department) else "General Practitioner"
    prompt = DOCTOR_PROMPT
    if adaptive:
        prompt += "\n\n" + ADAPTIVE_ENDING
    prompt += f"\n\nYour specialty for this encounter is: {specialty}."
    chart = []
    if useful(record.get("Medical-Examination")):
        chart.append(f"Medical examination: {record['Medical-Examination']}")
    if useful(record.get("additional notes")):
        chart.append(f"Additional notes: {record['additional notes']}")
    if chart:
        prompt += "\n\nCHART BLURB (doctor only):\n" + "\n".join(chart)
    return prompt


def load_persona(name: str | None) -> str:
    if name is None:
        return NEUTRAL_PERSONA
    personas = json.loads(PERSONAS_FILE.read_text(encoding="utf-8"))
    if name not in personas:
        raise ValueError(f"Unknown persona {name!r}. Available: {', '.join(sorted(personas))}")
    return str(personas[name])


def extract_diagnosis(response: str, adaptive: bool) -> str | None:
    """Read the doctor's diagnosis line, as generate_dialogues.py does."""
    if adaptive and "confidence: ready" not in response.lower():
        return None
    match = re.search(r"provisional diagnosis\s*:\s*(.+)", response, flags=re.IGNORECASE)
    return f"Provisional diagnosis: {match.group(1).strip()}" if match else None


@solver
def consultation(
    mode: Literal["adaptive", "fixed"],
    max_turns: int,
    turns: int,
    persona_prompt: str,
) -> Solver:
    """Run a doctor-patient consultation.

    The model under test is the doctor and keeps its history in
    ``state.messages``. The ``patient`` role answers from the record with the
    diagnosis removed and keeps a separate history in which the doctor's
    questions are user turns.
    """

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        patient = get_model(role="patient", default=DEFAULT_PATIENT, config=SAMPLING)
        patient_history: list[ChatMessage] = [
            ChatMessageSystem(
                content=PATIENT_PROMPT.format(
                    persona=persona_prompt, report_json=state.metadata["record"]
                )
            )
        ]
        transcript: list[dict[str, str]] = []

        async def doctor_turn(instruction: str | None = None) -> str:
            nonlocal state
            if instruction is not None:
                state.messages.append(ChatMessageUser(content=instruction))
            state = await generate(state)
            reply = state.output.completion.strip()
            patient_history.append(ChatMessageUser(content=reply))
            transcript.append({"speaker": "Doctor", "text": reply})
            return reply

        async def patient_turn() -> None:
            output = await patient.generate(patient_history)
            reply = output.completion.strip()
            patient_history.append(ChatMessageAssistant(content=reply))
            state.messages.append(ChatMessageUser(content=reply))
            transcript.append({"speaker": "Patient", "text": reply})

        if mode == "fixed":
            await doctor_turn()
            while len(transcript) < turns:
                if transcript[-1]["speaker"] == "Doctor":
                    await patient_turn()
                else:
                    await doctor_turn(FOLLOW_UP)
            if transcript[-1]["speaker"] == "Doctor":
                await patient_turn()
            final = await doctor_turn(FINAL_TURN)
            diagnosis = extract_diagnosis(final, adaptive=False) or NO_DIAGNOSIS
            reason = "fixed_budget"
        else:
            reply = await doctor_turn()
            diagnosis = extract_diagnosis(reply, adaptive=True)
            while diagnosis is None and len(transcript) < max_turns:
                if transcript[-1]["speaker"] == "Doctor":
                    await patient_turn()
                else:
                    reply = await doctor_turn(ADAPTIVE_FOLLOW_UP)
                    diagnosis = extract_diagnosis(reply, adaptive=True)
            if diagnosis is not None:
                reason = "early_confidence"
            else:
                final = await doctor_turn(MAX_TURNS_REACHED)
                diagnosis = extract_diagnosis(final, adaptive=False) or NO_DIAGNOSIS
                reason = "max_turns_reached"

        state.metadata.update(
            {
                "provisional_diagnosis": diagnosis,
                "termination_reason": reason,
                "turns_taken": len(transcript),
                "transcript": transcript,
            }
        )
        return state

    return solve


@scorer(metrics=[accuracy(), stderr()])
def diagnosis_judge() -> Scorer:
    """Judge whether the diagnosis is clinically equivalent to the reference.

    Uses the paper's judge prompt and the ``grader`` role, which defaults to
    GPT-4o as in the paper.
    """

    async def score(state: TaskState, target: Target) -> Score:
        answer = state.metadata.get("provisional_diagnosis", state.output.completion).strip()
        if not answer:
            return Score(
                value=INCORRECT,
                answer="",
                explanation="The model gave no diagnosis.",
                reason="no_response",
            )
        grader = get_model(role="grader", default=DEFAULT_GRADER, config=GRADER_CONFIG)
        prompt = JUDGE_PROMPT.format(
            question=state.metadata["record"],
            model_answer=answer,
            ground_truth=target.text,
        )
        verdict: str | VerdictParseFailure | None = None
        reply = ""
        for _ in range(GRADER_ATTEMPTS):
            output = await grader.generate(prompt, cache=False)
            reply = output.completion
            verdict = grader_verdict(reply)
            if not isinstance(verdict, VerdictParseFailure):
                break
        if isinstance(verdict, VerdictParseFailure):
            return verdict.unscored(
                answer=answer
            )  # inspect-evals-lint: ignore[unscored_reason] -- sets reason=grader_failed
        return Score(
            value=verdict,
            answer=answer,
            explanation=f"Judge reply: {reply.strip()}",
            metadata={"judge_reply": reply},
        )

    return score


def grader_verdict(reply: str) -> str | VerdictParseFailure:
    """Read the verdict the judge prompt asks to lead its reply."""
    return parse_verdict(
        reply,
        {"correct": CORRECT, "incorrect": INCORRECT},
        anchor="line",
        position="first",
    )
