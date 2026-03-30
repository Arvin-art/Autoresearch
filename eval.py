"""
EVAL.PY — DO NOT MODIFY THIS FILE AFTER SETUP.
This is your fixed measuring stick. Every score this produces is comparable
to every other score it has ever produced, only because it never changes.

Usage: uv run eval.py
Output: prints the score and a breakdown of failures
"""

import json
import os
import re
import sys
import time
from dotenv import load_dotenv
from groq import Groq
from schemas import ClinicalExtraction

load_dotenv()

EVALUATOR_MODEL = "llama-3.1-8b-instant"  # Groq's free high-limit model
MAX_RETRIES = 5
RETRY_DELAY = 10  # seconds between retries on rate limit
EVAL_PAUSE = 2    # mandatory pause between evaluations

_BP_FIX = re.compile(r'"bp"\s*:\s*(\d+/\d+)')

def _repair_json(raw: str) -> str:
    """Fix known LLM JSON errors before parsing. Targets "bp": 145/90 → "bp": "145/90"."""
    return _BP_FIX.sub(r'"bp": "\1"', raw)

# ─────────────────────────────────────────────────────────────────────────────
# Field weights must sum to 1.0
# ─────────────────────────────────────────────────────────────────────────────
FIELD_WEIGHTS = {
    "medications_current":       0.20,
    "medications_discontinued":  0.15,
    "diagnoses":                 0.15,
    "allergies":                 0.15,
    "labs":                      0.10,
    "chief_complaint":           0.08,
    "negated_symptoms":          0.07,
    "vitals":                    0.05,
    "patient":                   0.03,
    "dates":                     0.02,
}

def load_prompt() -> str:
    with open("prompt.md", "r") as f:
        return f.read().strip()

def load_data() -> tuple[list[dict], list[dict]]:
    with open("data/clinical_notes.json") as f:
        notes = json.load(f)
    with open("data/ground_truth.json") as f:
        ground_truth = json.load(f)
    return notes, ground_truth

def extract_with_llm(client: Groq, prompt: str, note: str) -> dict | None:
    """Call Groq to extract structured data from a single clinical note."""
    for attempt in range(MAX_RETRIES):
        try:
            response = client.chat.completions.create(
                model=EVALUATOR_MODEL,
                messages=[
                    {"role": "system", "content": prompt},
                    {"role": "user", "content": f"Extract structured data from this clinical note:\n\n{note}"}
                ],
                response_format={"type": "json_object"},
                temperature=0.0,  # deterministic for eval
                max_tokens=1024,
                timeout=30.0,
            )
            raw = _repair_json(response.choices[0].message.content)
            return ClinicalExtraction.model_validate_json(raw).model_dump()
        except Exception as e:
            err_str = str(e)
            # Salvage Groq's failed_generation (e.g. bp: 145/90 unquoted)
            if "json_validate_failed" in err_str:
                try:
                    body = getattr(e, 'body', {}) or {}
                    failed_gen = body.get('error', {}).get('failed_generation', '')
                    if failed_gen:
                        repaired = _repair_json(failed_gen)
                        return ClinicalExtraction.model_validate_json(repaired).model_dump()
                except Exception:
                    pass
            if "rate_limit" in err_str.lower():
                if attempt >= MAX_RETRIES - 1:
                    print(f"  Extraction failed after {MAX_RETRIES} attempts: {e}")
                    return None
                # Parse "Please try again in Xs" from error, fall back to RETRY_DELAY
                wait = RETRY_DELAY
                m = re.search(r'try again in (\d+)m(\d+(?:\.\d+)?)s', err_str)
                if m:
                    wait = int(m.group(1)) * 60 + float(m.group(2)) + 5
                else:
                    m2 = re.search(r'try again in (\d+(?:\.\d+)?)s', err_str)
                    if m2:
                        wait = float(m2.group(1)) + 5
                # TPD exhausted: sleep until UTC midnight with heartbeat
                if "per_day" in err_str or "tokens per day" in err_str.lower():
                    secs = 86400 - (time.time() % 86400)
                    print(f"  Daily token limit hit. Sleeping {secs/3600:.1f}h until UTC midnight...", flush=True)
                    deadline = time.time() + secs + 30
                    while time.time() < deadline:
                        chunk = min(60, deadline - time.time())
                        time.sleep(max(0, chunk))
                        remaining = deadline - time.time()
                        if remaining > 0:
                            print(f"  [heartbeat] still waiting, {remaining/3600:.1f}h remaining...", flush=True)
                else:
                    print(f"  Rate limit hit, waiting {wait:.0f}s...", flush=True)
                    time.sleep(wait)
            else:
                print(f"  Extraction failed: {e}")
                return None

def normalize(value) -> str:
    """Normalize values for comparison: lowercase, strip whitespace."""
    if value is None:
        return ""
    return str(value).lower().strip()

def score_list_field(extracted: list, expected: list) -> float:
    """
    Score a list field using set overlap (F1-like).
    E.g., ["metformin", "lisinopril"] vs ["metformin", "atorvastatin"]
    → 1 match out of 3 unique items = 0.50
    """
    if not expected:
        return 1.0 if not extracted else 0.5

    norm_extracted = {normalize(x) for x in (extracted or [])}
    norm_expected = {normalize(x) for x in expected}

    if not norm_expected:
        return 1.0

    matches = len(norm_extracted & norm_expected)
    precision = matches / len(norm_extracted) if norm_extracted else 0
    recall = matches / len(norm_expected)

    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)  # F1

def score_medication_list(extracted: list, expected: list) -> float:
    """
    Score medication lists where each item is {name, dose, frequency}.
    Name must match; dose and frequency are bonus points.
    """
    if not expected:
        return 1.0 if not extracted else 0.5
    if not extracted:
        return 0.0

    total_score = 0.0
    matched_expected = set()

    for ext_med in extracted:
        ext_name = normalize(ext_med.get("name", ""))
        for i, exp_med in enumerate(expected):
            if i in matched_expected:
                continue
            exp_name = normalize(exp_med.get("name", ""))
            if ext_name and exp_name and (ext_name in exp_name or exp_name in ext_name):
                # Name matches — check dose and frequency for bonus
                field_score = 0.5  # name alone
                if normalize(ext_med.get("dose", "")) == normalize(exp_med.get("dose", "")):
                    field_score += 0.25
                if normalize(ext_med.get("frequency", "")) == normalize(exp_med.get("frequency", "")):
                    field_score += 0.25
                total_score += field_score
                matched_expected.add(i)
                break

    # Penalty for hallucinated medications not in ground truth
    false_positives = len(extracted) - len(matched_expected)
    penalty = false_positives * 0.25

    recall = total_score / len(expected)
    return max(0.0, recall - penalty / len(expected))

def score_labs(extracted: list, expected: list) -> float:
    """
    Score lab results. Value must be numeric and correct; unit and flag are bonus.
    The key failure mode: extracting the reference range instead of the actual value.
    """
    if not expected:
        return 1.0 if not extracted else 0.5
    if not extracted:
        return 0.0

    total = 0.0
    matched = set()

    for ext_lab in extracted:
        ext_test = normalize(ext_lab.get("test", ""))
        ext_value = ext_lab.get("value")

        for i, exp_lab in enumerate(expected):
            if i in matched:
                continue
            exp_test = normalize(exp_lab.get("test", ""))

            if ext_test and exp_test and (ext_test in exp_test or exp_test in ext_test):
                field_score = 0.4  # test name matched
                # Check if value is numeric and approximately correct
                try:
                    ext_val = float(ext_value)
                    exp_val = float(exp_lab.get("value", 0))
                    if abs(ext_val - exp_val) / max(abs(exp_val), 0.001) < 0.05:
                        field_score += 0.4  # value correct
                    else:
                        field_score -= 0.2  # wrong value is worse than missing
                except (TypeError, ValueError):
                    pass  # couldn't parse as number

                if normalize(ext_lab.get("unit", "")) == normalize(exp_lab.get("unit", "")):
                    field_score += 0.1
                if normalize(ext_lab.get("flag", "")) == normalize(exp_lab.get("flag", "")):
                    field_score += 0.1

                total += max(0.0, field_score)
                matched.add(i)
                break

    return min(1.0, total / len(expected))

def score_single_example(extracted: dict, expected: dict) -> dict[str, float]:
    """Score all fields for one example. Returns a dict of field → score (0-1)."""
    if extracted is None:
        return {field: 0.0 for field in FIELD_WEIGHTS}

    scores = {}

    # Patient info
    p_ext = extracted.get("patient", {}) or {}
    p_exp = expected.get("patient", {}) or {}
    age_ok = abs(int(p_ext.get("age", -1)) - int(p_exp.get("age", 0))) <= 1 if p_ext.get("age") else 0
    gender_ok = normalize(p_ext.get("gender")) == normalize(p_exp.get("gender"))
    scores["patient"] = (0.5 * age_ok + 0.5 * gender_ok)

    # Chief complaint (partial credit for keyword overlap)
    scores["chief_complaint"] = score_list_field(
        normalize(extracted.get("chief_complaint", "")).split(),
        normalize(expected.get("chief_complaint", "")).split()
    )

    # Diagnoses — normalize whatever shape the LLM returns into a dict
    d_ext = extracted.get("diagnoses", {}) or {}
    if isinstance(d_ext, list):
        d_ext = d_ext[0] if d_ext else {}
    if not isinstance(d_ext, dict):
        d_ext = {}
    d_exp = expected.get("diagnoses", {}) or {}
    primary_ok = normalize(d_ext.get("primary", "")) in normalize(d_exp.get("primary", ""))
    secondary_score = score_list_field(d_ext.get("secondary", []), d_exp.get("secondary", []))
    scores["diagnoses"] = 0.5 * primary_ok + 0.5 * secondary_score

    # Medications — current (the hardest field)
    m_ext = extracted.get("medications", {}) or {}
    if isinstance(m_ext, list):
        m_ext = m_ext[0] if m_ext else {}
    if not isinstance(m_ext, dict):
        m_ext = {}
    m_exp = expected.get("medications", {}) or {}
    scores["medications_current"] = score_medication_list(
        m_ext.get("current", []), m_exp.get("current", [])
    )

    # Medications — discontinued (second hardest)
    scores["medications_discontinued"] = score_medication_list(
        m_ext.get("discontinued", []), m_exp.get("discontinued", [])
    )

    # Allergies
    scores["allergies"] = score_list_field(
        extracted.get("allergies", []), expected.get("allergies", [])
    )

    # Labs
    scores["labs"] = score_labs(
        extracted.get("labs", []), expected.get("labs", [])
    )

    # Vitals
    v_ext = extracted.get("vitals", {}) or {}
    if not isinstance(v_ext, dict):
        v_ext = {}
    v_exp = expected.get("vitals", {}) or {}
    vital_fields = ["bp", "hr", "temp_c", "spo2_pct"]
    vital_scores = []
    for vf in vital_fields:
        ext_v = normalize(v_ext.get(vf, ""))
        exp_v = normalize(v_exp.get(vf, ""))
        vital_scores.append(1.0 if ext_v and ext_v == exp_v else 0.0)
    scores["vitals"] = sum(vital_scores) / len(vital_scores) if vital_scores else 0.0

    # Dates
    d_ext = extracted.get("dates", {}) or {}
    if not isinstance(d_ext, dict):
        d_ext = {}
    d_exp = expected.get("dates", {}) or {}
    date_fields = ["symptom_onset", "admission"]
    date_scores = [1.0 if normalize(d_ext.get(f)) == normalize(d_exp.get(f)) else 0.0
                   for f in date_fields]
    scores["dates"] = sum(date_scores) / len(date_scores) if date_scores else 0.0

    # Negated symptoms
    scores["negated_symptoms"] = score_list_field(
        extracted.get("negated_symptoms", []), expected.get("negated_symptoms", [])
    )

    return scores

def run_evaluation(verbose: bool = True) -> float:
    """Run the full evaluation. Returns weighted accuracy score 0-100."""
    client = Groq(api_key=os.getenv("GROQ_API_KEY"))
    prompt = load_prompt()
    notes, ground_truth_data = load_data()

    gt_map = {item["id"]: item["ground_truth"] for item in ground_truth_data}

    all_field_scores = {field: [] for field in FIELD_WEIGHTS}
    failures = []

    if verbose:
        print(f"Running evaluation on {len(notes)} notes...", flush=True)

    for note_item in notes:
        note_id = note_item["id"]
        note_text = note_item["note"]
        expected = gt_map[note_id]

        extracted = extract_with_llm(client, prompt, note_text)
        field_scores = score_single_example(extracted, expected)
        
        time.sleep(EVAL_PAUSE)  # Mandatory pause to stay within rate limits

        for field, score in field_scores.items():
            all_field_scores[field].append(score)

        # Track worst-performing examples for the experimenter to learn from
        example_score = sum(
            FIELD_WEIGHTS[f] * field_scores[f] for f in FIELD_WEIGHTS
        )
        if example_score < 0.6:
            failures.append({
                "id": note_id,
                "score": round(example_score, 3),
                "weak_fields": [f for f in field_scores if field_scores[f] < 0.5],
                "note_excerpt": note_text[:200],
            })

    # Compute weighted overall score
    field_averages = {
        field: sum(scores) / len(scores)
        for field, scores in all_field_scores.items()
    }
    overall_score = sum(
        FIELD_WEIGHTS[field] * avg
        for field, avg in field_averages.items()
    ) * 100

    if verbose:
        print(f"\n{'='*50}")
        print(f"OVERALL SCORE: {overall_score:.1f}/100")
        print(f"{'='*50}")
        print("\nField breakdown:")
        for field, avg in sorted(field_averages.items(), key=lambda x: -x[1]):
            weight = FIELD_WEIGHTS[field]
            contribution = weight * avg * 100
            bar = "#" * int(avg * 20)
            print(f"  {field:<30} {avg:.2f}  ({contribution:.1f} pts)  {bar}")

        if failures:
            print(f"\nWorst {min(3, len(failures))} examples (for experimenter context):")
            for f in sorted(failures, key=lambda x: x["score"])[:3]:
                print(f"  Note #{f['id']} — score {f['score']:.2f}")
                print(f"  Weak fields: {', '.join(f['weak_fields'])}")
                print(f"  Excerpt: {f['note_excerpt'][:100]}...")
                print()

    # Write failures to a temp file for autoprompt.py to read
    with open("last_failures.json", "w") as f:
        json.dump({
            "score": round(overall_score, 2),
            "field_averages": {k: round(v, 3) for k, v in field_averages.items()},
            "worst_examples": sorted(failures, key=lambda x: x["score"])[:5],
        }, f, indent=2)

    return overall_score

if __name__ == "__main__":
    score = run_evaluation(verbose=True)
    print(f"\nval_score: {score:.2f}")
    sys.exit(0)