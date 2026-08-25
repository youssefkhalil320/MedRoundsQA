import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).parents[1]


def test_fixed_generation_and_evaluation(tmp_path):
    source = tmp_path / "one.json"
    dialogues = tmp_path / "dialogues.json"
    scores = tmp_path / "scores.json"
    source.write_text(json.dumps([{
        "id": "case-1",
        "specialty": "Internal Medicine",
        "record": {
            "Symptom-Name": "fatigue",
            "Department": "Internal Medicine",
            "ground_truth_diagnosis": "mock diagnosis"
        }
    }]), encoding="utf-8")

    subprocess.run([
        sys.executable, "generate_dialogues.py", "--input", str(source),
        "--output", str(dialogues), "--count", "1", "--turns", "2",
        "--doctor-model", "mock:doctor", "--patient-model", "mock:patient",
    ], cwd=ROOT, check=True)
    generated = json.loads(dialogues.read_text())
    assert generated[0]["result"]["provisional_diagnosis"] == "Provisional diagnosis: mock diagnosis"
    patient_system_leak = "ground_truth_diagnosis" in json.dumps(generated[0]["result"]["transcript"])
    assert not patient_system_leak

    subprocess.run([
        sys.executable, "evaluate_diagnoses.py", "--input", str(dialogues),
        "--output", str(scores), "--judge-model", "mock:judge",
    ], cwd=ROOT, check=True)
    assert json.loads(scores.read_text())["summary"]["accuracy"] == 1.0

