"""
Multi-model LLM API wrapper.
Supports: gpt-5.4, claude-sonnet-4-5, gemini-3-flash-preview, deepseek-v4-flash, hy3-preview
via skynetyu API.


Note: Gemini models use thinking/reasoning tokens that count against max_tokens.
      For Gemini, set max_tokens >= 4096 to ensure visible content is not truncated.

Usage:
    from llm_api import llm_call

    # 使用默认模型 (claude-sonnet-4-5)
    response = llm_call("Hello, how are you?")

    # 指定模型
    response = llm_call("Hello", model="gemini-3-flash-preview")

    # 指定参数 (Gemini needs larger max_tokens)
    response = llm_call("Hello", model="gemini-3-flash-preview", max_tokens=8192)
"""

import json
import time
import requests

# ──────────────────── Configuration ────────────────────

SECRET = "xdata#2023"
BASE_URL = "http://api-skynetyu.woa.com/v1/chat/completions"

# 支持的模型列表
SUPPORTED_MODELS = [
    "gpt-5.4",
    "claude-sonnet-4-5",
    "gemini-3-flash-preview",
    "deepseek-v4-flash",
    "hy3-preview",
]


# 默认模型
DEFAULT_MODEL = "claude-sonnet-4-5"


# ──────────────────── API Call ────────────────────

def llm_call(
    prompt: str,
    model: str = DEFAULT_MODEL,
    system_prompt: str = None,
    temperature: float = 0.0,
    max_tokens: int = 2048,
    n: int = 1,
    presence_penalty: float = 0,
    frequency_penalty: float = 0,
    max_retries: int = 3,
    retry_delay: float = 2.0,
    timeout: int = 180,
) -> str:
    """
    Call LLM API with specified model.

    Args:
        prompt: User message content
        model: Model name, one of SUPPORTED_MODELS
        system_prompt: Optional system prompt
        temperature: Sampling temperature (0.0 = deterministic)
        max_tokens: Maximum tokens in response
        n: Number of completions
        presence_penalty: Presence penalty
        frequency_penalty: Frequency penalty
        max_retries: Number of retry attempts
        retry_delay: Seconds to wait between retries
        timeout: Request timeout in seconds

    Returns:
        str: Model response text, or empty string on failure
    """
    if model not in SUPPORTED_MODELS:
        print(f"[warn] Model '{model}' not in supported list: {SUPPORTED_MODELS}")
        print(f"       Proceeding anyway...")

    # Build messages
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})

    params = {
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "n": n,
        "presence_penalty": presence_penalty,
        "frequency_penalty": frequency_penalty,
        "stream": False,
        "model": model,
    }

    headers = {"Authorization": f"Bearer {SECRET}"}

    for attempt in range(1, max_retries + 1):
        try:
            response = requests.post(
                url=BASE_URL,
                data=json.dumps(params),
                headers=headers,
                timeout=timeout,
            )

            if response.status_code == 200:
                ret = response.json()
                if "choices" in ret and len(ret["choices"]) > 0:
                    return ret["choices"][0]["message"]["content"].strip()
                else:
                    print(f"[warn] No 'choices' in response (attempt {attempt}): {response.text[:200]}")
            else:
                print(f"[warn] API status {response.status_code} (attempt {attempt}): {response.text[:200]}")

        except requests.exceptions.Timeout:
            print(f"[warn] Timeout after {timeout}s (attempt {attempt})")
        except Exception as e:
            print(f"[warn] API error (attempt {attempt}): {e}")

        if attempt < max_retries:
            time.sleep(retry_delay)

    print(f"[error] All {max_retries} attempts failed for model={model}")
    return ""


def llm_call_multi_turn(
    messages: list,
    model: str = DEFAULT_MODEL,
    **kwargs,
) -> str:
    """
    Multi-turn conversation API call.

    Args:
        messages: List of {"role": "user"/"assistant"/"system", "content": "..."}
        model: Model name
        **kwargs: Additional parameters passed to the API

    Returns:
        str: Model response text
    """
    if model not in SUPPORTED_MODELS:
        print(f"[warn] Model '{model}' not in supported list: {SUPPORTED_MODELS}")

    params = {
        "messages": messages,
        "temperature": kwargs.get("temperature", 0.0),
        "max_tokens": kwargs.get("max_tokens", 2048),
        "n": kwargs.get("n", 1),
        "presence_penalty": kwargs.get("presence_penalty", 0),
        "frequency_penalty": kwargs.get("frequency_penalty", 0),
        "stream": False,
        "model": model,
    }

    headers = {"Authorization": f"Bearer {SECRET}"}
    max_retries = kwargs.get("max_retries", 3)
    retry_delay = kwargs.get("retry_delay", 2.0)
    timeout = kwargs.get("timeout", 180)

    for attempt in range(1, max_retries + 1):
        try:
            response = requests.post(
                url=BASE_URL,
                data=json.dumps(params),
                headers=headers,
                timeout=timeout,
            )

            if response.status_code == 200:
                ret = response.json()
                if "choices" in ret and len(ret["choices"]) > 0:
                    return ret["choices"][0]["message"]["content"].strip()
                else:
                    print(f"[warn] No 'choices' in response (attempt {attempt})")
            else:
                print(f"[warn] API status {response.status_code} (attempt {attempt})")

        except Exception as e:
            print(f"[warn] API error (attempt {attempt}): {e}")

        if attempt < max_retries:
            time.sleep(retry_delay)

    return ""


# ──────────────────── Batch Call ────────────────────

def llm_batch_call(
    prompts: list,
    model: str = DEFAULT_MODEL,
    rate_limit: float = 1.0,
    **kwargs,
) -> list:
    """
    Batch process multiple prompts with rate limiting.

    Args:
        prompts: List of prompt strings
        model: Model name
        rate_limit: Seconds to wait between calls
        **kwargs: Additional parameters passed to llm_call

    Returns:
        list: List of response strings
    """
    results = []
    for i, prompt in enumerate(prompts):
        print(f"[{i+1}/{len(prompts)}] Calling {model}...")
        result = llm_call(prompt, model=model, **kwargs)
        results.append(result)
        if i < len(prompts) - 1:
            time.sleep(rate_limit)
    return results


# ──────────────────── Test ────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("  Multi-Model LLM API Test")
    print("=" * 60)

    test_prompt = "Please briefly introduce yourself in one sentence."

    for model in SUPPORTED_MODELS:
        print(f"\n--- Testing: {model} ---")
        response = llm_call(test_prompt, model=model, max_tokens=100)
        if response:
            print(f"  Response: {response[:150]}")
        else:
            print(f"  [FAILED] No response")

    print("\n" + "=" * 60)
    print("  Test Complete")
    print("=" * 60)
