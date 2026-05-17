import json, requests, time

SECRET = "xdata#2023"
BASE_URL = "http://api-skynetyu.woa.com/v1/chat/completions"
headers = {"Authorization": f"Bearer {SECRET}"}

model = "gemini-3-flash-preview"

# Test with increasing max_tokens
for max_tok in [1024, 2048, 4096, 8192]:
    params = {
        "messages": [{"role": "user", "content": "Describe a hotel stay in 50 words"}],
        "temperature": 0,
        "max_tokens": max_tok,
        "model": model,
    }
    try:
        resp = requests.post(url=BASE_URL, data=json.dumps(params), headers=headers, timeout=120)
        ret = resp.json()
        content = ret["choices"][0]["message"]["content"]
        finish = ret["choices"][0]["finish_reason"]
        usage = ret.get("usage", {})
        print(f"max_tokens={max_tok:>5d} | finish={finish:<8s} | completion_tokens={usage.get('completion_tokens','?'):>4s} | content_len={len(content):>4d} | preview={content[:80]}")
    except Exception as e:
        print(f"max_tokens={max_tok:>5d} | ERROR: {str(e)[:100]}")
    time.sleep(2)
