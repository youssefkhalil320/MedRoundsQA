<div align="center">

# 🩺 MedRoundsQA

### A Persona- and Difficulty-Aware Evaluation for Multi-Turn Medical Consultations

**Accepted at EMNLP 2026 Main Conference**

[![Hugging Face Dataset](https://img.shields.io/badge/🤗%20Dataset-MedRoundsQA-FFD21E)](https://huggingface.co/datasets/youssefkhalil320/MedRoundsQA)
![EMNLP 2026](https://img.shields.io/badge/EMNLP%202026-Main%20Conference-8A2BE2)

</div>

MedRoundsQA evaluates diagnostic LLMs through realistic doctor–patient conversations rather than complete, single-turn vignettes. It contains **1,387 cases across 17 specialties** from MedQA, MedMCQA, and NEJM, with controlled patient personas and difficulty labels.

<p align="center">
  <img src="assets/main-figure.png" alt="MedRoundsQA pipeline" width="100%">
  <br>
  <a href="main-figure.pdf">View the vector PDF</a>
</p>

## 🔍 Main findings

- **Interaction is hard:** diagnostic accuracy drops by **13.4–39.1 percentage points** from standardized single-turn input to multi-turn consultation across the 15 evaluated models.
- **Performance remains limited:** the best reported multi-turn accuracy is **41.9%**.
- **Conversation matters:** accuracy typically plateaus after **6–12 turns**, while patient communication personas shift accuracy by roughly **7–8 points**.

## 🚀 Quick start

### Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Add only the API keys you use to `.env`. For local models, install `requirements-local.txt` instead.

### Run an evaluation

Generate fixed-turn dialogues directly from the canonical JSON on Hugging Face:

```bash
python generate_dialogues.py \
  --input hf \
  --output outputs/gpt4o_t12.json \
  --mode fixed --turns 12 \
  --doctor-model openai:gpt-4o-2024-08-06 \
  --patient-model deepseek:deepseek-chat
```

Score the final diagnoses:

```bash
python evaluate_diagnoses.py \
  --input outputs/gpt4o_t12.json \
  --output outputs/gpt4o_t12_scores.json \
  --judge-model openai:gpt-4o-2024-08-06
```

Adaptive stopping:

```bash
python generate_dialogues.py \
  --input hf --output outputs/gpt4o_adaptive.json \
  --mode adaptive --max-turns 20 \
  --doctor-model openai:gpt-4o-2024-08-06 \
  --patient-model deepseek:deepseek-chat
```

Single-turn baseline:

```bash
python run_single_turn.py \
  --input hf --output outputs/gpt4o_single.json \
  --model openai:gpt-4o-2024-08-06
```

Use `--count 5` for a quick test. Runs resume from the output file by default; pass `--overwrite` to start again. A local model uses `vllm:<Hugging-Face-model-id>`. Persona names are listed in `personas.json` and selected with `--persona`.

### Run with Inspect

The same protocol is available as [Inspect](https://inspect.aisi.org.uk/) tasks. The model under test is the doctor, the `patient` role simulates the patient (default `deepseek/deepseek-chat`), and the `grader` role judges diagnoses (default `openai/gpt-4o-2024-08-06`), as in the paper.

```bash
uv sync
uv run inspect eval medroundsqa_inspect/tasks.py@medroundsqa_single_turn --model openai/gpt-4o-2024-08-06
uv run inspect eval medroundsqa_inspect/tasks.py@medroundsqa_multi_turn --model openai/gpt-4o-2024-08-06 \
  --model-role patient=deepseek/deepseek-chat --model-role grader=openai/gpt-4o-2024-08-06
```

`medroundsqa_multi_turn` defaults to adaptive stopping with a 20-utterance budget. Pass `-T mode=fixed -T turns=12` for a fixed budget and `-T persona=<name from personas.json>` for a patient persona. A judge reply without a verdict is retried up to three times and then left unscored, rather than counted as incorrect.

## 📤 Output

Generation files retain the row index, source ID, model settings, transcript, final diagnosis, and termination reason. Evaluation files contain per-case verdicts, overall accuracy, breakdowns when metadata is available, and a 95% Wilson interval. Judge failures count as incorrect and are reported explicitly.

## 🗂️ Code map

- `generate_dialogues.py` replaces the duplicated fixed/adaptive chat scripts.
- `run_single_turn.py` is the cleaned single-turn baseline.
- `evaluate_diagnoses.py` scores either output format with one judge protocol.
- `medroundsqa/` contains shared data, prompt, and model-backend code.
- `medroundsqa_inspect/` contains the Inspect tasks, which reuse the same prompts.

## 📌 Reproducibility notes

Model APIs can change, so use the exact snapshots from the paper where available and archive raw outputs. The cleaned implementation removes `ground_truth_diagnosis` before model inference and maintains separate, correctly oriented chat histories for doctor and patient.
