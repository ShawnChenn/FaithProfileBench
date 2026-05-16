import os
import random


random.seed(1958)
class Prompt:
    def __init__(self, prompt_path) -> None:
        assert os.path.isfile(prompt_path), "Please specify a prompt template"
        with open(prompt_path, 'r') as f:
            raw_prompts = f.read().splitlines()
        self.templates = [p.strip() for p in raw_prompts]
            
        self.historyList = []
        self.itemList = []
        self.trueSelection = ""
        self.profile = ""

    def __str__(self) -> str:
        prompt = self.templates[random.randint(0, len(self.templates)-1)]
        history_with_idx = [f"[{i+1}] {item}" for i, item in enumerate(self.historyList)]
        history = ", ".join(history_with_idx)
        cans_with_idx = [f"[{i+1}] {item}" for i, item in enumerate(self.itemList)]
        cans = ", ".join(cans_with_idx)
        prompt = prompt.replace("[HistoryHere]", history)
        prompt = prompt.replace("[CansHere]", cans)
        prompt = prompt.replace("[ProfileHere]", self.profile)
        prompt += " "

            
        return prompt
