import json, requests, time

SECRET = "xdata#2023"
BASE_URL = "http://api-skynetyu.woa.com/v1/chat/completions"
headers = {"Authorization": f"Bearer {SECRET}"}

model = "gemini-3-flash-preview"

# Test 1: Simple prompt, check full response
params = {
    "messages": [{"role": "user", "content": "Say hello"}],
    "temperature": 0,
    "max_tokens": 50,
    "model": model,
}

print("=== Test 1: Simple prompt ===")
resp = requests.post(url=BASE_URL, data=json.dumps(params), headers=headers, timeout=60)
print(f"Status: {resp.status_code}")
ret = resp.json()
print(f"Full response:\n{json.dumps(ret, indent=2, ensure_ascii=False)[:1000]}")

time.sleep(2)

# Test 2: With system prompt
params2 = {
    "messages": [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Say hello"},
    ],
    "temperature": 0,
    "max_tokens": 50,
    "model": model,
}

print("\n=== Test 2: With system prompt ===")
resp2 = requests.post(url=BASE_URL, data=json.dumps(params2), headers=headers, timeout=60)
print(f"Status: {resp2.status_code}")
ret2 = resp2.json()
print(f"Full response:\n{json.dumps(ret2, indent=2, ensure_ascii=False)[:1000]}")

time.sleep(2)

# Test 3: Larger max_tokens
params3 = {
    "messages": [{"role": "user", "content": "Describe a hotel in 30 words"}],
    "temperature": 0,
    "max_tokens": 512,
    "model": model,
}

print("\n=== Test 3: Larger max_tokens (512) ===")
resp3 = requests.post(url=BASE_URL, data=json.dumps(params3), headers=headers, timeout=60)
print(f"Status: {resp3.status_code}")
ret3 = resp3.json()
print(f"Full response:\n{json.dumps(ret3, indent=2, ensure_ascii=False)[:1000]}")
