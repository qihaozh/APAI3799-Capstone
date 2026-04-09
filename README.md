# Intermed

# Persona Injection Simulation

This project builds simulated doctor-patient conversations by injecting predefined patient personas into real-world medical dialogue seeds.

## What This Project Does

- Filters raw Chinese medical consultation data into structured seed records.
- Keeps clinically useful records that include diagnosis and treatment/suggestion content.
- Runs persona-driven multi-turn simulations to generate synthetic dialogues.
- Exports aggregate and per-persona outputs for evaluation.

Main scripts:

- `filter_dialogues_with_diagnosis_suggestion.py`
- `persona_simulation.py`

## Dataset Description

Dataset folder:

- `Medical-Dialogue-Dataset-Chinese/`

Source format and organization:

- Raw data is stored as yearly plain-text files, for example `2010.txt`, `2011.txt`, ...
- In this workspace, available years are: 2010-2016 and 2018-2020.
- Each file contains multiple records separated by lines like `id=<number>`.

Typical raw record structure:

- `id=<number>`
- Source URL line
- `Doctor faculty`
- `Description`
- `Dialogue`
- Diagnosis/suggestion section (format varies by year/source)

Diagnosis/suggestion schema variants handled by the parser:

- Schema A: `病情摘要及初步印象` + `总结建议`
- Schema B: `疾病诊断` + `药品`

How records are extracted:

- Dialogue content is extracted from the `Dialogue` section.
- Diagnosis and prescription/suggestion are extracted from either schema A or B.
- By default (strict mode), a record is kept only if both diagnosis and prescription/suggestion are present.

Unified output schema (JSON):

- `id` (sequential index: 1, 2, 3, ...)
- `case_id` (original source identity, e.g. `2018_5`)
- `faculty`
- `dialogue`
- `diagnosis`
- `prescription`

Data quality notes:

- Files are read as UTF-8 with `errors="ignore"`.
- Some records may have missing or noisy text fields.
- Faculty metadata may be empty in some entries.

## Setup

Use `.env` in project root:

```env
PATIENT_SIM_API_KEY=<your_key>
PATIENT_SIM_API_URL=https://generativelanguage.googleapis.com/v1beta
PATIENT_SIM_MODEL=gemini-3-flash-preview
# Optional
# PATIENT_SIM_DOCTOR_MODEL=gemini-3-flash-preview
# PATIENT_SIM_MAX_WORKERS=4
```

## Step 1: Build Seed Data

Script: `filter_dialogues_with_diagnosis_suggestion.py`

Recommended JSON output:

```bash
python filter_dialogues_with_diagnosis_suggestion.py \
  --dataset-dir Medical-Dialogue-Dataset-Chinese \
  --format json \
  --output-file outputs/diagnosis_suggestion/merged_dialogues.json
```

Optional TXT output:

```bash
python filter_dialogues_with_diagnosis_suggestion.py \
  --dataset-dir Medical-Dialogue-Dataset-Chinese \
  --format txt \
  --output-file outputs/diagnosis_suggestion/merged_dialogues.txt
```

Useful options:

- `--years 2010,2011`: process only selected year files.
- `--allow-partial`: include records with either diagnosis or prescription (not both).

## Step 2: Run Persona Simulation

```bash
python persona_simulation.py \
  --seed-json outputs/diagnosis_suggestion/merged_dialogues.json \
  --sample-count 10 \
  --personas articulate_structured,anxious_worried \
  --max-workers 6 \
  --output-dir outputs/simulated_dialogues \
  --rounds 10 \
  --timeout-seconds 90 \
  --max-retries 5 \
  --dialogue-max-retries 3
```

Common options:

- `--seed-json`: merged seed file path.
- `--sample-count`: number of seed dialogues (`5`, `10`, `all`).
- `--sample-id`: filter by merged `id` range(s), e.g. `1-100`, `200-400`, `1-100,200-400`.
- `--personas`: comma-separated persona names.
- `--max-workers`: number of dialogues generated concurrently (set `1` for sequential mode).
- `--rounds`: dialogue turns.
- `--fail-fast`: stop immediately on first failed dialogue.
- `--continue-on-error`: continue and log failures (default behavior).

Concurrency note:

- Start with `--max-workers 4` to `6`, then increase gradually if API quota allows.
- If you see frequent `429` or timeout errors, reduce `--max-workers` first.

Selection behavior:

- If `--sample-id` is provided, seed records are filtered by merged `id` first.
- `--sample-count` is then applied on the filtered subset.

Available personas:

- `articulate_structured`
- `limited_knowledge_plain`
- `passive_brief`
- `vague_distracted`
- `anxious_worried`
- `internet_influenced`
- `poor_timeline_memory`
- `symptom_focused_sensitive`

## Outputs

Simulation outputs are written to:

- `<output-dir>/aggregate/dialogues.json`
- `<output-dir>/aggregate/summary.json`
- `<output-dir>/aggregate/failures.json`
- `<output-dir>/<persona_name>/...`

### Reinforcement Learning (RL) Compatibility
The generated `dialogues.json` structures conversations to directly support Reinforcement Learning (RL) training for Dialog Systems, specifically enabling Dialogue State Tracking (DST). 
Each `turn` in the output contains:
- `doctor_utterance` / `patient_utterance`: The natural language text of the turn.
- `doctor_acts` / `patient_acts`: Immediate *Intents* and *Slots* mapped for this specific turn (the Action Space for RL).
- `patient_state`: The cumulative *Belief State* of the patient up to the current turn, tracking all symptoms, durations, and medical history revealed so far (the State Space for RL).

## End-to-End Quick Start

1. Filter and merge seed records.
2. Run persona simulation on merged seed file.

Example:

```bash
python filter_dialogues_with_diagnosis_suggestion.py \
  --dataset-dir Medical-Dialogue-Dataset-Chinese \
  --format json \
  --output-file outputs/diagnosis_suggestion/merged_dialogues.json

python persona_simulation.py \
  --seed-json outputs/diagnosis_suggestion/merged_dialogues.json \
  --sample-id 1-100 \
  --sample-count 5 \
  --personas articulate_structured \
  --max-workers 4 \
  --output-dir outputs/simulated_dialogues_run_5
```