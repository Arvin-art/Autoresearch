import json
import os
import time
from dotenv import load_dotenv
from openai import OpenAI
from tqdm import tqdm

load_dotenv()

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY", os.getenv("GEMINI_API_KEY")),
)

# ─────────────────────────────────────────────────────────────────────────────
# These templates deliberately include the tricky cases LLMs get wrong:
#   - discontinued medications mixed in with current ones
#   - negated symptoms ("denies fever")
#   - lab values with reference ranges in parentheses
#   - allergies vs. adverse drug reactions
#   - multiple dates (admission, onset, procedure)
# ─────────────────────────────────────────────────────────────────────────────

GENERATION_PROMPT = """
Generate ONE realistic synthetic clinical note for an emergency department setting.
Each note MUST include ALL of the following complexity traps that commonly fool AI:

TRAP 1 — Medication confusion: Include at least one DISCONTINUED medication alongside
current medications. Make it realistic (e.g., stopped due to side effects last year).

TRAP 2 — Negation: Include at least one negated symptom (e.g., "patient denies chest
pain", "no fever noted", "denies shortness of breath").

TRAP 3 — Lab values with reference ranges: Write lab values in clinical format, e.g.,
"Troponin I: 1.2 ng/mL (ref: 0.0-0.04, elevated)". The actual value is 1.2, not the
reference range.

TRAP 4 — Allergy vs. adverse reaction: Distinguish true allergies (immunologic) from
intolerances or adverse reactions. E.g., "NKDA" (no known drug allergies) but
"Intolerant to codeine (nausea)" is NOT an allergy.

TRAP 5 — Multiple dates: Include admission date, symptom onset date, and at least one
procedure date. They should be different.

For each note, also produce a GROUND TRUTH JSON with this exact schema:
{{
  "patient": {{"age": <int>, "gender": "<male|female>"}},
  "chief_complaint": "<string>",
  "diagnoses": {{
    "primary": "<string>",
    "secondary": ["<string>", ...]
  }},
  "medications": {{
    "current": [
      {{"name": "<string>", "dose": "<string>", "frequency": "<string>"}}
    ],
    "discontinued": [
      {{"name": "<string>", "dose": "<string>", "reason": "<string>"}}
    ]
  }},
  "allergies": ["<substance: reaction>" or "NKDA"],
  "labs": [
    {{"test": "<string>", "value": <number>, "unit": "<string>", "flag": "<normal|low|high>"}}
  ],
  "vitals": {{
    "bp": "<systolic/diastolic>",
    "hr": <int>,
    "temp_c": <float>,
    "spo2_pct": <int>
  }},
  "dates": {{
    "symptom_onset": "<YYYY-MM-DD>",
    "admission": "<YYYY-MM-DD>"
  }},
  "negated_symptoms": ["<symptom the patient explicitly denied>"]
}}

IMPORTANT:
- Use realistic but entirely fictional patient names, dates, and values
- Vary the conditions: mix cardiac, respiratory, metabolic, neurological cases
- Keep notes 150-250 words each (realistic length)
- Ensure the ground truth JSON is 100% consistent with the note text

Return your response as a single JSON object with exactly these three keys:
  "id": <int>,
  "note": "<full clinical note text>",
  "ground_truth": {{ <the ground truth object above> }}
"""

MODEL_NAME = "stepfun/step-3.5-flash:free"
RETRY_DELAY = 5  # seconds to wait before retrying a failed call


def generate_one_note(note_id: int, max_attempts: int = 3) -> dict | None:
    """Generate a single clinical note. Returns the note dict or None on failure."""
    for attempt in range(max_attempts):
        try:
            response = client.chat.completions.create(
                model=MODEL_NAME,
                messages=[{"role": "user", "content": GENERATION_PROMPT}],
                response_format={"type": "json_object"},
            )
            data = json.loads(response.choices[0].message.content)

            # Model returns a single object — validate it has the required keys
            if not isinstance(data, dict) or "note" not in data or "ground_truth" not in data:
                raise ValueError(f"Missing required keys. Got: {list(data.keys()) if isinstance(data, dict) else type(data)}")

            data["id"] = note_id
            return data

        except Exception as e:
            if attempt < max_attempts - 1:
                tqdm.write(f"  Note {note_id} attempt {attempt + 1} failed: {e}. Retrying in {RETRY_DELAY}s...")
                time.sleep(RETRY_DELAY)
            else:
                tqdm.write(f"  Note {note_id} failed after {max_attempts} attempts. Skipping.")
                return None


def generate_dataset(n: int = 20) -> list[dict]:
    print(f"Generating {n} clinical notes via {MODEL_NAME}")
    print(f"Strategy: 1 note per API call ({n} calls total)\n")

    all_notes: list[dict] = []

    with tqdm(total=n, unit="note", desc="Generating") as pbar:
        for i in range(n):
            note = generate_one_note(note_id=i + 1)
            if note:
                all_notes.append(note)
            pbar.update(1)
            time.sleep(1)  # avoid rate-limit 429s

    print(f"\nGenerated {len(all_notes)}/{n} notes successfully.")
    return all_notes

if __name__ == "__main__":
    dataset = generate_dataset(n=20)

    # Split into notes and ground truth (keep them separate)
    notes = [{"id": d["id"], "note": d["note"]} for d in dataset]
    ground_truth = [{"id": d["id"], "ground_truth": d["ground_truth"]} for d in dataset]

    with open("data/clinical_notes.json", "w") as f:
        json.dump(notes, f, indent=2)

    with open("data/ground_truth.json", "w") as f:
        json.dump(ground_truth, f, indent=2)

    print("Saved to data/clinical_notes.json and data/ground_truth.json")
    print("\nPreview of note #1:")
    print(notes[0]["note"][:300] + "...")
    print("\nPreview of ground truth #1:")
    print(json.dumps(ground_truth[0]["ground_truth"], indent=2)[:400] + "...")