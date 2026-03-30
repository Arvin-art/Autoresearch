"""
AUTOPROMPT.PY — The main loop.
Run: uv run autoprompt.py
Stop: Ctrl+C at any time. The current state is always clean (either committed or reverted).
"""

import json
import os
import subprocess
import sys
import time
import csv
from datetime import datetime
from pathlib import Path
from dotenv import load_dotenv
from groq import Groq
import git

load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

EXPERIMENTER_MODEL = "llama-3.3-70b-versatile"
RESULTS_FILE = "results.tsv"
FAILURES_FILE = "last_failures.json"
MIN_IMPROVEMENT = 0.3  # minimum score gain to keep a change (avoids noise)

# ─────────────────────────────────────────────────────────────────────────────

def log(msg: str):
    timestamp = datetime.now().strftime("%H:%M:%S")
    print(f"[{timestamp}] {msg}", flush=True)

def read_prompt() -> str:
    return Path("prompt.md").read_text().strip()

def write_prompt(new_prompt: str):
    Path("prompt.md").write_text(new_prompt)

def read_program() -> str:
    return Path("program.md").read_text().strip()

def read_failures() -> dict:
    if Path(FAILURES_FILE).exists():
        with open(FAILURES_FILE) as f:
            return json.load(f)
    return {}

def run_eval() -> float:
    """Run eval.py as a subprocess, streaming output live. Returns the score."""
    process = subprocess.Popen(
        ["uv", "run", "eval.py"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,  # merge stderr so errors appear inline
        text=True,
        encoding="utf-8",
        errors="replace",
        env={**os.environ, "PYTHONUNBUFFERED": "1"},
    )
    score = None
    for line in process.stdout:
        print(f"  {line}", end="", flush=True)
        if line.startswith("val_score:"):
            score = float(line.split(":")[1].strip())
    process.wait()
    if score is None:
        raise RuntimeError("Could not parse score from eval.py output")
    return score

def get_experimenter_suggestion(
    current_prompt: str,
    current_score: float,
    failures: dict,
    history: list[dict]
) -> tuple[str, str]:
    """Ask Gemini to propose ONE improvement to the prompt."""

    program = read_program()

    # Format recent history for context
    history_text = ""
    if history:
        recent = history[-3:]  # last 3 experiments
        history_text = "\n\nRECENT EXPERIMENT HISTORY:\n"
        for h in recent:
            history_text += f"  [{h['status'].upper()}] Score: {h['score_before']:.1f} → {h['score_after']:.1f} | {h['description']}\n"

    # Format failure details
    failures_text = ""
    if failures:
        field_avgs = failures.get("field_averages", {})
        weak_fields = [f for f, v in field_avgs.items() if v < 0.6]
        failures_text = f"""
CURRENT FIELD SCORES: {json.dumps(field_avgs)}

WEAKEST FIELDS: {', '.join(weak_fields)}

WORST EXAMPLE:
{json.dumps(failures.get('worst_examples', [])[:1])}
"""

    prompt_to_experimenter = f"""
{program}

---
CURRENT STATE:

Current prompt (in prompt.md):
```
{current_prompt}
```

Current overall score: {current_score:.1f}/100
{failures_text}
{history_text}

---
YOUR TASK:

Based on the weakest fields and failure examples above, propose ONE specific improvement
to the prompt. Think about which failure mode from the program.md is most responsible
for the current errors.

Return your response as JSON with two fields:
{{
  "description": "One sentence describing what change you made and why",
  "new_prompt": "The complete new prompt.md content"
}}

Return only valid JSON. No other text.
"""

    response = client.chat.completions.create(
        model=EXPERIMENTER_MODEL,
        messages=[{"role": "user", "content": prompt_to_experimenter}],
        response_format={"type": "json_object"},
        temperature=0.7,
        timeout=60.0,
        max_tokens=1024,
    )

    try:
        content = response.choices[0].message.content
        result = json.loads(content)
        
        description = result.get("description", "No description provided")
        new_prompt = result.get("new_prompt")
        
        if new_prompt is None:
            raise ValueError("Experimenter did not return a 'new_prompt' field.")
            
        # Ensure new_prompt is a string. If it's a dict/list, stringify it
        if not isinstance(new_prompt, str):
            new_prompt = json.dumps(new_prompt) if isinstance(new_prompt, (dict, list)) else str(new_prompt)
            
        return str(description), str(new_prompt)
        
    except (json.JSONDecodeError, KeyError, ValueError) as e:
        log(f"Failed to parse experimenter response: {e}")
        log(f"Raw response: {response.choices[0].message.content[:500]}...")
        raise e

def git_commit(repo: git.Repo, message: str):
    repo.index.add(["prompt.md"])
    repo.index.commit(message)

def git_revert(repo: git.Repo):
    # Soft reset moves HEAD back without touching the working tree,
    # then restore only prompt.md from the (now-current) HEAD.
    # This preserves edits to autoprompt.py, eval.py, etc.
    repo.git.reset("--soft", "HEAD~1")
    repo.git.checkout("--", "prompt.md")

def log_result(commit_hash: str, score_before: float, score_after: float,
               status: str, description: str):
    file_exists = Path(RESULTS_FILE).exists()
    with open(RESULTS_FILE, "a", newline="") as f:
        writer = csv.writer(f, delimiter="\t")
        if not file_exists:
            writer.writerow(["commit", "score_before", "score_after", "delta", "status", "description"])
        writer.writerow([
            commit_hash[:7],
            f"{score_before:.2f}",
            f"{score_after:.2f}",
            f"{score_after - score_before:+.2f}",
            status,
            description,
        ])

def initialize_baseline(repo: git.Repo) -> float:
    """Run eval on the starting prompt and make the first commit."""
    log("Running baseline evaluation...")
    score = run_eval()
    log(f"Baseline score: {score:.1f}/100")

    repo.index.add(["prompt.md"])
    repo.index.commit(f"baseline: initial prompt (score={score:.1f})")

    commit_hash = repo.head.commit.hexsha
    log_result(commit_hash, 0.0, score, "keep", "baseline")

    return score

def run_loop():
    repo = git.Repo(".")
    history = []

    # Check if this is the first run
    try:
        current_score = None
        # Try to read last score from results file
        if Path(RESULTS_FILE).exists():
            with open(RESULTS_FILE) as f:
                rows = list(csv.DictReader(f, delimiter="\t"))
                if rows:
                    current_score = float(rows[-1]["score_after"])

        if current_score is None:
            current_score = initialize_baseline(repo)
    except git.exc.InvalidGitRepositoryError:
        log("Error: not a git repository. Run 'git init' first.")
        sys.exit(1)

    best_score = current_score
    log(f"Starting optimization loop. Current score: {current_score:.1f}/100")
    log("Press Ctrl+C at any time to stop cleanly.")
    log("-" * 50)

    iteration = 0

    while True:
        iteration += 1
        log(f"\n── Iteration {iteration} | Current: {current_score:.1f} | Best: {best_score:.1f} ──")

        current_prompt = read_prompt()
        failures = read_failures()

        # Ask experimenter for an improvement
        log("Asking experimenter for suggestion...")
        try:
            description, new_prompt = get_experimenter_suggestion(
                current_prompt, current_score, failures, history
            )
            log(f"Proposed: {description}")
        except Exception as e:
            err_str = str(e)
            if "429" in err_str or "rate_limit" in err_str.lower() or "400" in err_str:
                if "per_day" in err_str or "tokens per day" in err_str.lower():
                    secs_until_midnight = 86400 - (time.time() % 86400)
                    log(f"Groq daily limit hit. Sleeping {secs_until_midnight/3600:.1f}h until UTC midnight...")
                    time.sleep(secs_until_midnight + 30)
                elif "failed_generation" in err_str or "failed to generate json" in err_str.lower():
                    log("Groq failed to generate JSON. This can happen with long outputs or complex prompts. Retrying in 10s...")
                    time.sleep(10)
                else:
                    log("Groq rate limited or temporary issue. Sleeping 60s...")
                    time.sleep(60)
            else:
                log(f"Experimenter failed: {e}. Retrying in 10s...")
                time.sleep(10)
            continue

        if new_prompt.strip() == current_prompt.strip():
            log("Experimenter returned unchanged prompt. Skipping.")
            continue

        # Write the new prompt and commit
        write_prompt(new_prompt)
        git_commit(repo, f"experiment: {description}")
        commit_hash = repo.head.commit.hexsha

        # Evaluate
        eval_start = time.time()
        log("Running evaluation...")
        try:
            new_score = run_eval()
        except Exception as e:
            log(f"Eval crashed: {e}. Reverting.")
            git_revert(repo)
            log_result(commit_hash, current_score, 0.0, "crash", description)
            history.append({"status": "crash", "score_before": current_score,
                           "score_after": 0.0, "description": description})
            continue
        eval_elapsed = time.time() - eval_start

        delta = new_score - current_score
        log(f"Score: {current_score:.1f} -> {new_score:.1f} ({delta:+.1f}) | eval took {eval_elapsed:.0f}s")

        if delta >= MIN_IMPROVEMENT:
            # Keep the change
            status = "keep"
            current_score = new_score
            if current_score > best_score:
                best_score = current_score
            log(f"KEEP (+{delta:.1f}) | New best: {best_score:.1f}" if current_score >= best_score else f"KEEP (+{delta:.1f})")
        else:
            # Revert
            status = "discard"
            reason = "no improvement" if delta >= 0 else f"regressed by {-delta:.1f}"
            log(f"✗ DISCARD ({reason})")
            git_revert(repo)

        log_result(commit_hash, current_score - delta if status == "keep" else current_score,
                   new_score, status, description)
        history.append({
            "status": status,
            "score_before": current_score - delta if status == "keep" else current_score,
            "score_after": new_score,
            "description": description,
        })

        # Brief pause to respect rate limits
        time.sleep(3)

if __name__ == "__main__":
    try:
        run_loop()
    except KeyboardInterrupt:
        print("\n\nStopped cleanly. Results saved to results.tsv")
        print("Best prompt is in prompt.md (or check git log for the best commit)")