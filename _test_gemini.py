import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "api"))
from llm_api import llm_call

# Simple test
simple = llm_call("Say hi in one word", model="gemini-3-flash-preview", max_tokens=10)
print(f"Simple test: '{simple}'")

# JSON test
json_test = llm_call('Output this JSON: {"test": "hello"}', model="gemini-3-flash-preview", max_tokens=50)
print(f"JSON test: '{json_test}'")

# Longer response test  
longer = llm_call("Describe a hotel in 50 words", model="gemini-3-flash-preview", max_tokens=200)
print(f"Longer test ({len(longer)} chars): '{longer[:100]}'")
