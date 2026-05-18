"""
Generate user profiles for the 132 verified samples using 4 LLM models.

Input:  data_json/merged_all_pattern_judged_with_history.json
        - Reads only samples with verified labels (132 samples)
        - Uses the existing `interaction_history_text` field (already text-formatted)

Output: data_json/new_profiles_{model}.json  (one file per model)

Models: claude-sonnet-4-5,  deepseek-v4-flash, hy3-preview
"""
import hashlib
import json
import os
import sys
import time
from tqdm import tqdm

# Add project root to path so we can import llm_api
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "api"))

from llm_api import llm_call

# ── Config ──
INPUT_FILE = os.path.join(PROJECT_ROOT, "data_json", "merged_all_pattern_judged_with_history.json")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "data_json")

# "claude-sonnet-4-5",
# 
# "hy3-preview",
# "deepseek-v4-flash",
MODELS = [
    "gemini-3-flash-preview",
]

RATE_LIMIT = 3.0       # seconds between API calls
MAX_RETRIES = 2
SAVE_INTERVAL = 10     # checkpoint every N samples
MAX_HISTORY_CHARS = 16000  # truncate very long histories to avoid token limits


# ── Prompt ──
def create_prompt(interaction_history_text: str) -> str:
    """Build the profile generation prompt from pre-formatted interaction history."""

    # Truncate if too long
    if len(interaction_history_text) > MAX_HISTORY_CHARS:
        interaction_history_text = interaction_history_text[:MAX_HISTORY_CHARS] + "\n... [truncated]"

    return f"""You are a faithful summarizer. Your task is to produce a concise natural language user profile by summarizing ONLY the observed evidence in the interaction history below. This is an evidence-grounded summarization task, NOT a latent preference inference task; every claim in your generated profile must be directly traceable to specific items, ratings, or review statements in the history.

Given USER HISTORY:
{interaction_history_text}

Each interaction is chronologically ordered and includes item attributes (title, category), the user's explicit rating (1-5, where 1=strongly dislike and 5=strongly like), and review text.

Generate the profile in valid JSON format with exactly one key: "user_profile".

Rules:
1. The value of "user_profile" should be a concise, evidence-grounded profile of around 300-400 words.
2. Summarize ONLY what is explicitly observed: item categories the user interacted with, ratings the user gave, and sentiments the user expressed in reviews.
3. Describe chronological patterns across early, middle, and late stages ONLY when the observed evidence clearly supports a shift. If no temporal change is evident, state that the user's observed behavior remains consistent; do NOT fabricate temporal evolution.
4. Clearly distinguish between positively-rated items (rating >= 4) and negatively-rated items (rating <= 2). Do NOT describe negatively-rated or criticized items as the user's interests.
5. DO NOT infer latent motivations, psychological traits, unstated preferences, or any information not directly present in the input.
6. DO NOT hallucinate items, item details, categories, or behavioral patterns not explicitly recorded in the history.
7. Output valid JSON only, without markdown, explanations, or additional text."""


def parse_profile_json(raw_text: str) -> str:
    """Extract user_profile from JSON response."""
    text = raw_text.strip()

    # Remove markdown code fences if present
    if text.startswith("```"):
        lines = text.split("\n")
        lines = [l for l in lines if not l.strip().startswith("```")]
        text = "\n".join(lines).strip()

    try:
        obj = json.loads(text)
        if isinstance(obj, dict) and "user_profile" in obj:
            return obj["user_profile"]
        elif isinstance(obj, dict) and "temporal_preference_summary" in obj:
            # fallback: accept old key name
            return obj["temporal_preference_summary"]
        elif isinstance(obj, dict):
            for v in obj.values():
                if isinstance(v, str) and len(v) > 20:
                    return v
        return text
    except json.JSONDecodeError:
        return text


# ── Data loading ──
def get_sample_id(sample: dict) -> str:
    """Build a stable ID without keeping original_profiling_model in output."""
    raw = "||".join([
        sample.get("user_id", ""),
        sample.get("dataset", ""),
        sample.get("interaction_history_text", ""),
    ])
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


def load_verified_samples(input_file: str) -> list:
    """Load only the 132 verified samples."""
    print(f"Loading data from: {input_file}")
    with open(input_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    results = data["results"]
    verified = [
        r for r in results
        if "verified_is_faithful" in r.get("pattern_judge_output", {})
    ]

    print(f"Total samples: {len(results)}, Verified: {len(verified)}")
    return verified


def load_existing_output(output_file: str) -> dict:
    """Load already-generated profiles to support resume."""
    if not os.path.exists(output_file):
        return {}
    try:
        with open(output_file, "r", encoding="utf-8") as f:
            profiles = json.load(f)

        existing = {}
        for p in profiles:
            if not p.get("generated_profile") or p["generated_profile"] == "FAILED":
                continue

            sample_id = p.get("sample_id")
            if not sample_id:
                sample_id = get_sample_id(p)
                p["sample_id"] = sample_id

            # Normalize old output format if it exists.
            p.pop("original_profile", None)
            p.pop("original_profiling_model", None)
            if "new_profiling_model" in p and "profiling_model" not in p:
                p["profiling_model"] = p.pop("new_profiling_model")
            else:
                p.pop("new_profiling_model", None)

            existing[sample_id] = p

        print(f"  Loaded {len(existing)} existing profiles from {output_file}")
        return existing
    except Exception:
        return {}


def save_output(profiles: list, output_file: str):
    os.makedirs(os.path.dirname(output_file) or ".", exist_ok=True)
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(profiles, f, indent=2, ensure_ascii=False)


# ── Main ──
def generate_profiles_for_model(model: str, verified_samples: list):
    """Generate profiles for all verified samples using a specific model."""

    output_file = os.path.join(OUTPUT_DIR, f"new_profiles_{model}.json")
    existing = load_existing_output(output_file)

    # Build work list
    todo = []
    done_profiles = list(existing.values())

    for sample in verified_samples:
        sample_id = get_sample_id(sample)
        if sample_id in existing:
            continue  # already done
        todo.append(sample)

    if not todo:
        print(f"  [{model}] All {len(verified_samples)} samples already processed!")
        return done_profiles

    print(f"  [{model}] To process: {len(todo)} / {len(verified_samples)}")

    for idx, sample in enumerate(tqdm(todo, desc=f"  {model}")):
        sample_id = get_sample_id(sample)
        user_id = sample["user_id"]
        history_text = sample.get("interaction_history_text", "")

        if not history_text:
            done_profiles.append({
                "sample_id": sample_id,
                "user_id": user_id,
                "dataset": sample["dataset"],
                "profiling_model": model,
                "generated_profile": "FAILED",
            })
            continue

        prompt = create_prompt(history_text)

        # Call API with retry
        # Gemini models use thinking tokens that count against max_tokens,
        # so we need a larger budget (8192) to ensure the actual content fits.
        max_tok = 8192 if "gemini" in model else 2048
        content = ""
        for retry in range(MAX_RETRIES):
            content = llm_call(prompt, model=model, max_tokens=max_tok, temperature=0)
            if content:
                break
            print(f"    Retry {retry + 1}/{MAX_RETRIES} for {user_id}")
            time.sleep(2)

        profile_text = parse_profile_json(content) if content else "FAILED"

        done_profiles.append({
            "user_id": user_id,
            "dataset": sample["dataset"],
            "profiling_model": model,
            "generated_profile": profile_text,
            "interaction_history_text": history_text,
        })

        # Checkpoint
        if (idx + 1) % SAVE_INTERVAL == 0:
            save_output(done_profiles, output_file)

        time.sleep(RATE_LIMIT)

    # Final save
    save_output(done_profiles, output_file)
    success = sum(1 for p in done_profiles if p["generated_profile"] != "FAILED")
    print(f"  [{model}] Done! {success}/{len(done_profiles)} successful. Saved to {output_file}")
    return done_profiles


def main(models: str = "all"):
    """
    Generate profiles for verified samples.

    Args:
        models: Comma-separated model names, or "all" for all 4 models.
                Example: "claude-sonnet-4-5,deepseek-v4-flash"
    """
    # Determine which models to run
    if models == "all":
        model_list = MODELS
    else:
        model_list = [m.strip() for m in models.split(",")]
        for m in model_list:
            if m not in MODELS:
                print(f"[warn] Unknown model: {m}. Available: {MODELS}")

    print("=" * 70)
    print("  Generate Profiles for Verified Samples")
    print("=" * 70)
    print(f"  Models: {model_list}")

    # Load data
    verified = load_verified_samples(INPUT_FILE)

    # Process each model
    for model in model_list:
        print(f"\n{'─' * 60}")
        print(f"  Model: {model}")
        print(f"{'─' * 60}")
        generate_profiles_for_model(model, verified)

    print(f"\n{'=' * 70}")
    print("  All Done!")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    import fire
    fire.Fire(main)
