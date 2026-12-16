"""Shared chat client for every LLM-based baseline and CTF stage (OpenRouter API).

All requests go to the OpenRouter chat-completions endpoint, which uses the
OpenAI request format with ``provider/model`` identifiers (for example
``openai/gpt-4o``). Set your key before running anything that calls a model:

    export OPENROUTER_API_KEY="xxxx"        # replace xxxx with your OpenRouter key

The placeholder ``xxxx`` is refused at call time, so a forgotten key fails
loudly instead of sending a request. The key is read from the environment only
and is never written to disk by this code.
"""

import json
import os
import time
import urllib.error
import urllib.request

PLACEHOLDER_KEY = "xxxx"
OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY", PLACEHOLDER_KEY)
OPENROUTER_URL = os.environ.get("OPENROUTER_API_URL", "https://openrouter.ai/api/v1/chat/completions")
DEFAULT_MODEL = "openai/gpt-4o"


def require_api():
    """Fail early when the OpenRouter key has not been provided."""
    if not OPENROUTER_API_KEY or OPENROUTER_API_KEY == PLACEHOLDER_KEY:
        raise ValueError("Set OPENROUTER_API_KEY to your OpenRouter key (the placeholder 'xxxx' is not a key)")


def chat(prompt, model=DEFAULT_MODEL, system_prompt="", temperature=0, max_tokens=4096,
         timeout=180, max_retries=3, sleep_secs=3):
    """One chat completion at a fixed temperature; returns the answer text.

    Retries with linear back-off on connection errors, timeouts, HTTP 429 and
    HTTP 5xx. Returns an empty string when every attempt fails, so callers keep
    their existing "empty response" handling. Error details are not logged
    because response bodies can echo request headers.
    """
    require_api()
    messages = ([{"role": "system", "content": system_prompt}] if system_prompt else []) + [
        {"role": "user", "content": prompt}]
    payload = json.dumps({"model": model, "messages": messages, "temperature": temperature,
                          "max_tokens": max_tokens}).encode()
    headers = {"Content-Type": "application/json", "Authorization": "Bearer " + OPENROUTER_API_KEY}
    for attempt in range(1, max_retries + 1):
        request = urllib.request.Request(OPENROUTER_URL, data=payload, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                body = json.load(response)
            content = ((body.get("choices") or [{}])[0].get("message") or {}).get("content")
            if content and content.strip():
                return content.strip()
        except urllib.error.HTTPError as exc:
            if exc.code not in (429,) and exc.code < 500:
                break  # a client error (for example an unknown model) will not fix itself
        except (urllib.error.URLError, TimeoutError, OSError, ValueError):
            pass
        if attempt < max_retries:
            time.sleep(sleep_secs * attempt)
    return ""
