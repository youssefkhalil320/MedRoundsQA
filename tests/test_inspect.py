import json
import os

import pytest
from inspect_ai import Task, eval
from inspect_ai.dataset import MemoryDataset
from inspect_ai.model import ModelOutput, get_model
from inspect_ai.scorer import CORRECT, INCORRECT
from inspect_ai.solver import generate
from inspect_evals_utils import VerdictParseFailure

from medroundsqa_inspect.tasks import (
    NEUTRAL_PERSONA,
    consultation,
    diagnosis_judge,
    doctor_system_prompt,
    extract_diagnosis,
    grader_verdict,
    load_persona,
    medroundsqa_multi_turn,
    medroundsqa_single_turn,
    record_to_sample,
)

ROW = {
    "id": 7,
    "specialty": "Internal Medicine",
    "record": {
        "Symptom-Name": "polyuria, polydipsia",
        "Medical-Examination": "ECG shows a short QT interval",
        "additional notes": "NA",
        "Department": "emergency",
        "ground_truth_diagnosis": "Hypercalcemia",
    },
}


def mock(*replies: str):
    return get_model(
        "mockllm/model",
        custom_outputs=[ModelOutput.from_content("mockllm/model", r) for r in replies],
    )


def test_single_turn_sample_hides_the_diagnosis():
    sample = record_to_sample(ROW, "nejm", multi_turn=False)
    assert sample.id == "nejm-7"
    assert sample.target == "Hypercalcemia"
    assert "Hypercalcemia" not in sample.input
    assert "ground_truth_diagnosis" not in sample.metadata["record"]
    assert json.loads(sample.metadata["record"])["Symptom-Name"] == "polyuria, polydipsia"
    assert sample.metadata["source"] == "nejm"


def test_doctor_prompt_matches_reference():
    prompt = doctor_system_prompt(ROW["record"], adaptive=True)
    assert "CONFIDENCE: READY" in prompt
    assert prompt.endswith(
        "Your specialty for this encounter is: emergency.\n\n"
        "CHART BLURB (doctor only):\nMedical examination: ECG shows a short QT interval"
    )
    assert "Hypercalcemia" not in prompt
    assert "CONFIDENCE: READY" not in doctor_system_prompt(ROW["record"], adaptive=False)


def test_extract_diagnosis():
    ready = "CONFIDENCE: READY\nProvisional diagnosis: hypercalcemia of malignancy"
    assert extract_diagnosis(ready, adaptive=True) == (
        "Provisional diagnosis: hypercalcemia of malignancy"
    )
    assert extract_diagnosis("Provisional diagnosis: x", adaptive=True) is None
    assert extract_diagnosis("Provisional diagnosis: x", adaptive=False) == (
        "Provisional diagnosis: x"
    )
    assert extract_diagnosis("Any vomiting?", adaptive=False) is None


def test_grader_verdict():
    assert grader_verdict("correct") == CORRECT
    assert grader_verdict("Incorrect.") == INCORRECT
    assert isinstance(grader_verdict("I cannot judge this."), VerdictParseFailure)


def test_personas():
    assert load_persona(None) == NEUTRAL_PERSONA
    assert "simple" in load_persona("education_2_elementary")
    with pytest.raises(ValueError):
        load_persona("not_a_persona")


def test_single_turn_end_to_end():
    task = Task(
        dataset=MemoryDataset([record_to_sample(ROW, "nejm", multi_turn=False)]),
        solver=generate(),
        scorer=diagnosis_judge(),
    )
    [log] = eval(
        task,
        model=mock("Hypercalcemia"),
        model_roles={"grader": mock("correct")},
        display="none",
    )
    assert log.status == "success"
    [sample] = log.samples
    assert sample.scores["diagnosis_judge"].value == CORRECT


@pytest.mark.parametrize(
    ("mode", "doctor", "transcript_length", "reason"),
    [
        (
            "adaptive",
            [
                "Hello, how can I help you today?",
                "CONFIDENCE: READY\nProvisional diagnosis: hypercalcemia",
            ],
            3,
            "early_confidence",
        ),
        (
            "fixed",
            [
                "Hello, how can I help you today?",
                "Any vomiting?",
                "Provisional diagnosis: hypercalcemia",
            ],
            5,
            "fixed_budget",
        ),
    ],
)
def test_multi_turn_end_to_end(mode, doctor, transcript_length, reason):
    adaptive = mode == "adaptive"
    task = Task(
        dataset=MemoryDataset([record_to_sample(ROW, "nejm", multi_turn=True, adaptive=adaptive)]),
        solver=consultation(mode=mode, max_turns=20, turns=3, persona_prompt=NEUTRAL_PERSONA),
        scorer=diagnosis_judge(),
    )
    patient = mock("I keep needing to pee and I am always thirsty.", "No vomiting.")
    [log] = eval(
        task,
        model=mock(*doctor),
        model_roles={"patient": patient, "grader": mock("correct")},
        display="none",
    )
    assert log.status == "success"
    [sample] = log.samples
    assert sample.metadata["termination_reason"] == reason
    assert len(sample.metadata["transcript"]) == transcript_length
    assert sample.metadata["provisional_diagnosis"] == "Provisional diagnosis: hypercalcemia"
    assert sample.scores["diagnosis_judge"].value == CORRECT
    doctor_view = json.dumps([m.text for m in sample.messages])
    assert "Hypercalcemia" not in doctor_view


def test_grader_parse_failure_is_unscored():
    task = Task(
        dataset=MemoryDataset([record_to_sample(ROW, "nejm", multi_turn=False)]),
        scorer=diagnosis_judge(),
    )
    [log] = eval(
        task,
        model=mock("Hypercalcemia"),
        model_roles={"grader": mock("unsure", "unsure", "unsure")},
        display="none",
    )
    [sample] = log.samples
    assert sample.scores["diagnosis_judge"].reason == "grader_failed"


@pytest.mark.dataset_download
@pytest.mark.skipif(not os.getenv("RUN_DATASET_DOWNLOAD_TESTS"), reason="downloads the dataset")
@pytest.mark.parametrize("make_task", [medroundsqa_single_turn, medroundsqa_multi_turn])
def test_dataset(make_task):
    samples = list(make_task().dataset)
    assert len(samples) == 1387
    assert len({s.id for s in samples}) == 1387
    assert {s.metadata["source"] for s in samples} == {"medmcqa", "medqa", "nejm"}
