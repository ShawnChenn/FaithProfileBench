<div align="center">
  <h1>FaithProfile-Bench<br>Evaluating Faithfulness in LLM-Generated User Profiles</h1>

  <!-- Add the arXiv URL when the paper is available. -->
  <img src="https://img.shields.io/badge/Paper-Coming_Soon-A42C25?style=for-the-badge&logo=arxiv&logoColor=white" alt="Paper coming soon">
  <a href="https://github.com/ShawnChenn/FaithProfileBench">
    <img src="https://img.shields.io/badge/FaithProfileBench-000000?style=for-the-badge&logo=github&logoColor=white" alt="GitHub repository">
  </a>
  <a href="https://huggingface.co/datasets/chrisCCC/FaithProfile">
    <img src="https://img.shields.io/badge/FaithProfile_Dataset-fcd022?style=for-the-badge&logo=huggingface&logoColor=000" alt="FaithProfile dataset on Hugging Face">
  </a>
</div>

---

> “The user **shifted entirely to dining in Philadelphia**.”
>
> *Then why did they keep giving South Jersey restaurants high ratings?*

**FaithProfile-Bench** evaluates whether a user's interaction history supports the claims in an LLM-generated profile. The benchmark covers **three review datasets**, **ten profiling models**, and **five types of faithfulness errors**. We also provide **Counterfactual-based Temporal Faithfulness (CTF)**, a method for testing whether claims about changing preferences depend on the order of events.

## News

- **December 2026** · The [FaithProfile dataset page](https://huggingface.co/datasets/chrisCCC/FaithProfile) is available on Hugging Face. This repository includes sample annotations and evaluation code.

## What is FaithProfile-Bench?

In the opening example, **shifted** implies a change over time, and **entirely** rules out continued dining elsewhere. Yet high ratings for South Jersey restaurants appear throughout the user's review history. FaithProfile-Bench classifies this error as **unsupported temporal evolution (P5)**.

### Error patterns

| ID | Pattern | Example of an unsupported claim |
|:---:|---|---|
| P1 | Unsupported content hallucination | The profile mentions a spa visit that never appears in the reviews. |
| P2 | Behavioral overgeneralization | One positive review of a resort becomes “always chooses resorts.” |
| P3 | Unsupported attribution | The profile says the user booked a hotel for its location, although the review gives no reason. |
| P4 | Temporal event distortion | The profile places a city stay before a beach trip when the history shows the reverse. |
| P5 | Unsupported temporal evolution | The profile claims the user switched to dining exclusively in Philadelphia, yet they continued to rate South Jersey restaurants highly. |

## Benchmark Statistics

| Scope | Coverage |
|---|---|
| Source datasets | TripAdvisor, Yelp2019, Amazon Movies & TV |
| Profiling models | 7 API models and 3 locally deployed models listed in the [data card](DATA_CARD.md) |
| Annotations | Binary labels, graded scores, P1–P5 flags, and claim-level evidence checks |
| Repository sample | 30 TripAdvisor profiles from 5 models, with 9 labeled faithful and 21 unfaithful |

The sample counts describe only the files in this repository. See the [data card](DATA_CARD.md) for model identifiers, source-data terms, and limitations.

## Dataset

Visit [chrisCCC/FaithProfile on Hugging Face](https://huggingface.co/datasets/chrisCCC/FaithProfile) for the dataset release.

### Data Files and Join Key

GitHub includes [data/final_labels.csv](data/final_labels.csv). To work with the full dataset locally, place both JSONL files alongside the CSV in `data/`. Git ignores these two files because each exceeds 10 MB.

| File | Contents per row | When to use it |
|---|---|---|
| `faithprofile_1060.jsonl` | User profile, interaction history, final labels, and scores | Load evaluation inputs and reference answers. |
| `final_labels.csv` | Profile ID, final labels, scores, and score source (`score_source`) | Compute summary statistics, filter profiles, and calculate evaluation metrics. |
| `evidence.jsonl` | Labels for each of P1–P5, claims flagged as errors, and supporting quotes from the interaction history | Trace each judgment to its evidence and compare annotation rounds. |

**Join all three files on `source_index`.** Each file contains one row per profile and the same 1,060 unique profile IDs. Use `history_id` to group profiles based on the same interaction history. Multiple profiles can share one history.

### GitHub Sample

The repository includes two sample JSON files. Each has a `metadata` object and a `results` array.

| File | What to read |
|---|---|
| [adjudicated_annotations.json](data_json/adjudicated_annotations.json) | Final profile labels, scores, and pattern flags under `adjudicated_annotation` |
| [evidence_annotations.json](data_json/evidence_annotations.json) | Claim checks and explanations under `annotation.claim_checks` and `annotation.summary` |

Use `dataset`, `user_id`, and `profiling_model` together to identify a profile. The full release is planned for paper acceptance. Original reviews and item metadata remain subject to each provider's terms.

### Quick Start

From the repository root, inspect the sample with Python's standard library. This requires no API credentials.

```bash
python - <<'PY'
import json
from collections import Counter
from pathlib import Path

data = json.loads(Path("data_json/adjudicated_annotations.json").read_text(encoding="utf-8"))
labels = Counter(row["adjudicated_annotation"]["binary_label"] for row in data["results"])
print(dict(sorted(labels.items())))
PY
```

Expected output is `{'faithful': 9, 'unfaithful': 21}`.

## Counterfactual-based Temporal Faithfulness

CTF pairs a profile generated from the original history with one generated from the same interactions in reverse order. Reversing the history preserves the events while changing their order. A claim such as “the user shifted from resorts to city hotels” should respond to that change.

| Step | Operation | Output |
|:---:|---|---|
| 1 | Extract temporal claims from both profiles. | `step1_extracted_claims.json` |
| 2 | Check the claims against the original and reversed histories. | `step2_grounded_claims.json` |
| 3 | Score factual validity and sensitivity to event order. | `step3_ctf_scores.json` |

The final score combines validity and sensitivity through **S<sub>CTF</sub> = S<sub>valid</sub> × S<sub>sens</sub>**.

## Installation

```bash
git clone https://github.com/ShawnChenn/FaithProfileBench.git
cd FaithProfileBench
python -m venv .venv
source .venv/bin/activate
python -m pip install requests numpy scikit-learn
```

### API configuration

For `api_a`, replace the placeholder chat completions URL in both [1_dynamic_preference_extractor.py](causal_faithfulness/baselines/1_dynamic_preference_extractor.py) and [llm_utils.py](causal_faithfulness/baselines/llm_utils.py). Set the token in your shell.

```bash
export LLM_API_TOKEN="your-token"
```

## How to Run

### Prepare the inputs

The CTF pipeline requires profile text and interaction histories in addition to the sample annotations.

- **Original profiles** — Save a JSON array as `original_profiles.json`. Each record should include `user_id`, `original_profiling_model`, `dataset`, and `profile`.
- **Counterfactual profiles** — Generate profiles from chronologically reversed histories and save them as `counterfactual_profiles.json`. Step 1 matches records by `user_id` and `original_profiling_model`. Run one dataset at a time.
- **Histories** — Place the original JSONL files under the paths in [DATASET_PATHS](causal_faithfulness/baselines/llm_utils.py). For TripAdvisor, use `datasets/TripAdvisor/train_with_labels_len70.jsonl`. Keep `historyList`, `reviewList`, `categoryList`, and `ratingList` aligned for each `user_id`.

### Run the three stages

Run these Bash commands from the repository root. The current wrapper calls functions missing from stages 2 and 3, so use the individual scripts.

```bash
B=causal_faithfulness/baselines
OUT=benchmark_results/ctf_output
mkdir -p "$OUT"

python "$B/1_dynamic_preference_extractor.py" \
  --original original_profiles.json \
  --counterfactual counterfactual_profiles.json \
  --output "$OUT/step1_extracted_claims.json" --backend api_a

python "$B/2_temporal_fact_grounder.py" \
  --extracted_claims "$OUT/step1_extracted_claims.json" \
  --output "$OUT/step2_grounded_claims.json" \
  --base_dir . --backend api_a --concurrency 5 --resume

python "$B/3_temporal_disorder_detector.py" \
  --grounded_claims "$OUT/step2_grounded_claims.json" \
  --output "$OUT/step3_ctf_scores.json" \
  --backend api_a --concurrency 5 --resume
```

### Evaluate P4 and P5

Use `--gt_from_ctf` only when the original profiles carry gold labels in `active_patterns`. Missing labels default to an empty list. The first command uses fixed thresholds. Use the sweep on validation data to select thresholds.

```bash
python "$B/eval_ctf_patterns.py" \
  --ctf_results "$OUT/step3_ctf_scores.json" --gt_from_ctf \
  --ablation hybrid_p4valid --threshold_p4 0.51 --threshold_p5 0.67

python "$B/eval_ctf_patterns.py" \
  --ctf_results "$OUT/step3_ctf_scores.json" --gt_from_ctf \
  --ablation hybrid_p4valid --sweep
```

### Baselines

[run_benchmark.py](run_benchmark.py) uses [bench_data_loader.py](causal_faithfulness/baselines/bench_data_loader.py) to join labels with source profiles and histories. Prepare those files before running the benchmark. See the [baseline scripts](causal_faithfulness/baselines/) for model-specific dependencies and checkpoints.

```bash
# Random baseline
python run_benchmark.py --method random

# LLM-as-a-Judge baseline
python causal_faithfulness/baselines/llm_as_a_judge.py

# StepJudge baseline
python causal_faithfulness/baselines/step_judge_baseline.py \
  --total_samples 200 --datasets TripAdvisor Yelp2019 \
  --pattern_balanced --concurrency 5

# PPL baseline
python causal_faithfulness/baselines/spirit_ppl_baseline.py \
  --model_name lmsys/vicuna-7b-v1.5 --threshold 15.0

# MiniCheck baseline
python causal_faithfulness/baselines/minicheck_baseline.py \
  --model_name flan-t5-large --threshold 0.06

# AlignScore baseline
python causal_faithfulness/baselines/alignscore_baseline.py \
  --ckpt_path ./AlignScore-large.ckpt --threshold 0.5
```

## Project Structure

```text
FaithProfileBench/
├── causal_faithfulness/
│   └── baselines/          # CTF stages, evaluation scripts, and baselines
├── data/
│   ├── faithprofile_1060.jsonl  # Local download
│   ├── final_labels.csv
│   └── evidence.jsonl           # Local download
├── data_json/
│   ├── adjudicated_annotations.json
│   └── evidence_annotations.json
├── DATA_CARD.md           # Data sources, profiling models, and limitations
└── run_benchmark.py       # Benchmark runner
```

## Citation

We will add the arXiv link and BibTeX entry when the paper is available.
