# README.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

```bash
# Run a single evaluation (scores prompt.md against 20 test cases)
uv run eval.py

# Run the autonomous optimization loop (runs overnight, Ctrl+C to stop cleanly)
uv run autoprompt.py

# Regenerate the dataset (only if data/ needs to be rebuilt — requires OPENROUTER_API_KEY)
uv run generate_data.py
```

All commands use `uv run` — the `.venv` is managed by uv (`pyproject.toml`).

## Architecture

This project is an autonomous prompt optimizer for clinical NLP. The core loop:

```
autoprompt.py → suggests prompt change → writes prompt.md → git commits
    ↓
eval.py (subprocess) → calls Groq to extract from 20 notes → scores vs ground_truth.json
    ↓
delta >= 0.3 pts → keep commit | delta < 0.3 → git reset --soft + checkout prompt.md only
    ↓
results.tsv ← append row | last_failures.json ← overwrite
```

### File roles

| File | Role | Mutable by loop? |
|------|------|-----------------|
| `prompt.md` | The prompt being optimized — the only thing the loop changes | Yes |
| `program.md` | Instructions to the experimenter LLM about how to suggest changes | No |
| `eval.py` | Fixed measuring stick — scores are only comparable if this never changes | No |
| `schemas.py` | Pydantic v2 models for parsing/coercing Groq extraction output | No |
| `autoprompt.py` | The loop controller | No |
| `data/clinical_notes.json` | 20 synthetic ED notes with deliberate complexity traps | No |
| `data/ground_truth.json` | Answer key for all 20 notes | No |
| `results.tsv` | Append-only log of every experiment (commit hash, scores, keep/discard) | Append only |
| `last_failures.json` | Written by eval.py after each run; read by autoprompt.py for context | Overwritten |

### Two-model design

- **Evaluator** (`llama-3.1-8b-instant`, 500k TPD free): called 20× per iteration inside `eval.py`. Fast, cheap, deterministic (`temperature=0.0`).
- **Experimenter** (`llama-3.3-70b-versatile`, 100k TPD free): called once per iteration inside `autoprompt.py`. Reads failures + history, proposes ONE prompt change.

Both are Groq. `GROQ_API_KEY` in `.env` is the only required credential.

### Scoring

`eval.py` scores 10 fields with fixed weights (sum = 1.0). Heaviest fields:
- `medications_current` (0.20) — hardest; LLMs confuse discontinued with current
- `medications_discontinued` (0.15)
- `diagnoses` (0.15) — LLMs mix symptoms into diagnoses
- `allergies` (0.15) — LLMs conflate intolerances with true allergies

The scorer uses F1 for list fields, partial credit for medications (name=0.5, dose=0.25, freq=0.25), and penalizes hallucinated entries.

### JSON repair pipeline

`llama-3.1-8b-instant` emits `"bp": 145/90` (unquoted division expression = invalid JSON). Groq rejects this with a `400 json_validate_failed` but includes the raw content in `error.failed_generation`. The pipeline:

1. Normal path: `response.content` → `_repair_json()` → `ClinicalExtraction.model_validate_json()`
2. 400 path: `e.body['error']['failed_generation']` → `_repair_json()` → `ClinicalExtraction.model_validate_json()`

`_repair_json()` is a single regex: `"bp": 145/90` → `"bp": "145/90"`.

`schemas.py` handles shape coercions that survive the repair: `diagnoses.primary` as list → takes first element; `dates.*` as null → `""`; `allergies` as list of dicts → `"name: reaction"` strings; `labs.value` as string → `float`.

### Git revert safety

`git_revert()` uses `reset --soft HEAD~1` + `checkout -- prompt.md` — this undoes only `prompt.md`, leaving `autoprompt.py`, `eval.py`, and all other tracked files untouched. Never use `reset --hard` here.

### Rate limit handling

Groq returns structured rate limit errors. Both `eval.py` and `autoprompt.py` detect:
- Per-minute limit: parse `"try again in Xm Ys"` from the error, sleep that duration + 5s
- Per-day (TPD) limit: sleep until UTC midnight (`86400 - time.time() % 86400`)
