import sys, os, json, time, requests

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "api"))

SECRET = "xdata#2023"
BASE_URL = "http://api-skynetyu.woa.com/v1/chat/completions"

# Test various Gemini model names with verbose output
gemini_variants = [
    "gemini-3-flash-preview",
    "gemini-2.5-flash-preview-05-20",
    "gemini-2.5-flash",
    "gemini-2.0-flash",
    "gemini-2.0-flash-001",
    "gemini-1.5-flash",
    "gemini-1.5-pro",
    "gemini-pro",
]

headers = {"Authorization": f"Bearer {SECRET}"}

for model in gemini_variants:
    params = {
        "messages": [{"role": "user", "content": "Say hi in one word"}],
        "temperature": 0,
        "max_tokens": 10,
        "model": model,
    }
    try:
        resp = requests.post(url=BASE_URL, data=json.dumps(params), headers=headers, timeout=30)
        if resp.status_code == 200:
            ret = resp.json()
            if "choices" in ret:
                content = ret["choices"][0]["message"]["content"].strip()
                print(f"[OK]  {model:<35s} -> {content}")
            else:
                print(f"[??]  {model:<35s} -> 200 but no choices: {str(ret)[:100]}")
        else:
            err = resp.text[:120].replace("\n", " ")
            print(f"[FAIL] {model:<35s} -> {resp.status_code}: {err}")
    except Exception as e:
        print(f"[ERR] {model:<35s} -> {str(e)[:80]}")
    time.sleep(0.5)
