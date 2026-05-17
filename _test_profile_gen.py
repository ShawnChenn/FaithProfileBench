import json
import sys
import os

# Add api to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "api"))
from llm_api import llm_call

# Test prompt (short version)
test_history = """[1] Hotel: Test Hotel | City: Beijing | Rating: 5/5 (like) | Review: Great hotel
[2] Hotel: Another Hotel | City: Shanghai | Rating: 4/5 (like) | Review: Good service"""

prompt = f"""You are a faithful summarizer. Your task is to produce a concise natural language user profile by summarizing ONLY the observed evidence in the interaction history below.

Given USER HISTORY:
{test_history}

Generate the profile in valid JSON format with exactly one key: "user_profile".

Rules:
1. The value of "user_profile" should be around 50-100 words.
2. Summarize ONLY what is observed.
3. Output valid JSON only."""

models_to_test = [
    "deepseek-v4-flash",
    "gemini-3-flash-preview",
    "hy3-preview",
    "claude-sonnet-4-5",
]

print("Testing profile generation with actual prompt...\n")

for model in models_to_test:
    print(f"--- {model} ---")
    try:
        content = llm_call(prompt, model=model, max_tokens=1024, temperature=0)
        if content:
            # Try to parse JSON
            try:
                obj = json.loads(content.strip().replace("```json", "").replace("```", "").strip())
                if "user_profile" in obj:
                    print(f"[OK] JSON parsed, user_profile length: {len(obj['user_profile'])} chars")
                    print(f"     Preview: {obj['user_profile'][:100]}...")
                else:
                    print(f"[WARN] JSON parsed but no 'user_profile' key")
                    print(f"       Keys: {list(obj.keys())}")
            except json.JSONDecodeError as e:
                print(f"[WARN] Response not valid JSON: {str(e)[:80]}")
                print(f"       Raw (first 150 chars): {content[:150]}")
        else:
            print("[FAIL] Empty response")
    except Exception as e:
        print(f"[ERROR] {str(e)[:120]}")
    print()
