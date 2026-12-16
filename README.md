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

- **December 15, 2026** ? Nine Amazon Movies & TV profiles were edited and relabeled from `mostly_faithful` to `fully_faithful`. Their `score_source` fields are blank. The edits changed the strict binary labels and left the lenient labels unchanged.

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

GitHub includes [data/faithprofile_1021.jsonl](data/faithprofile_1021.jsonl) and [data/final_labels.csv](data/final_labels.csv). These files are sufficient for the baseline evaluations. For claim-level analysis and the three-file consistency check, place the separately distributed `evidence.jsonl` in `data/`.

| File | Contents per row | When to use it |
|---|---|---|
| `faithprofile_1021.jsonl` | User profile, interaction history, final labels, and scores | Load evaluation inputs and reference answers. |
| `final_labels.csv` | Profile ID, final labels, scores, and score source (`score_source`) | Compute summary statistics, filter profiles, and calculate evaluation metrics. |
| `evidence.jsonl` | Labels for each of P1–P5, claims flagged as errors, and supporting quotes from the interaction history | Trace each judgment to its evidence and compare annotation rounds. |

**Join all three files on `source_index`.** Each file contains one row per profile and the same 1,021 unique profile IDs after exact deduplication of profile and history pairs. Use `history_id` to group profiles based on the same interaction history. Multiple profiles can share one history.

### GitHub Sample

The repository includes two sample JSON files. Each has a `metadata` object and a `results` array.

| File | What to read |
|---|---|
| [adjudicated_annotations.json](data_json/adjudicated_annotations.json) | Final profile labels, scores, and pattern flags under `adjudicated_annotation` |
| [evidence_annotations.json](data_json/evidence_annotations.json) | Claim checks and explanations under `annotation.claim_checks` and `annotation.summary` |

Use `dataset`, `user_id`, and `profiling_model` together to identify a profile. Original reviews and item metadata remain subject to each provider's terms.

### Quick Start

After [installation](#installation), run these commands from the repository root. Random and Majority use `data/faithprofile_1021.jsonl`. None of these commands calls a model.

```bash
python run_benchmark.py --method random
python run_benchmark.py --method majority
python run_benchmark.py --method eval --eval_predictions benchmark_results/random_preds.json
```

When all three files are present, run `python causal_faithfulness/baselines/bench_data_loader.py --check` to verify that the labels and evidence match each profile.

The deduplicated release contains **1,021 profiles** across TripAdvisor (436), Yelp2019 (404), and Amazon Movies & TV (181). Strict evaluation uses `binary_label` and counts 30 faithful profiles. With `--lenient`, the runner counts both `fully_faithful` and `mostly_faithful` as faithful (275 profiles).

Use `--max_items 10` for ten profiles in total, `--gt_file path/to/profiles.jsonl` for another release-format input, or `--dry_run` to check loading without inference. The runner saves metrics to `benchmark_results/benchmark_results.json` and predictions to separate method files. Use a different `--output_dir` per run to keep previous metrics. For external predictions, supply a JSON array of objects with `source_index` and `pred_label` (1 for faithful, 0 for unfaithful).

## Counterfactual-based Temporal Faithfulness

CTF pairs a profile generated from the original history with one generated from the same interactions in reverse order. Reversing the history preserves the events while changing their order. A claim such as “the user shifted from resorts to city hotels” should respond to that change.

| Step | Operation | Output |
|:---:|---|---|
| 1 | Extract temporal claims from both profiles. | `step1_extracted_claims.json` |
| 2 | Check the claims against the original and reversed histories. | `step2_grounded_claims.json` |
| 3 | Score factual validity and sensitivity to event order. | `step3_ctf_scores.json` |

The final score combines validity and sensitivity through **S<sub>CTF</sub> = S<sub>valid</sub> × S<sub>sens</sub>**.

## Installation

Use Python 3.10 or later. The shell examples use Bash.

```bash
git clone https://github.com/ShawnChenn/FaithProfileBench.git
cd FaithProfileBench
python -m venv .venv
source .venv/bin/activate
python -m pip install requests numpy scikit-learn
```

### API configuration

All LLM-based methods call the [OpenRouter](https://openrouter.ai) chat-completions API, which uses the OpenAI request format with `provider/model` names. Set your key before running anything that calls a model. Only use a key and endpoint that you are allowed to send the profile and review text to.

```bash
export OPENROUTER_API_KEY="xxxx"        # replace xxxx with your OpenRouter key
```

The key is read from the environment only. The code refuses the placeholder `xxxx`, so a forgotten key fails before any request is sent. Pass another model with `--model` (for example `openai/gpt-4o-mini`).

## How to Run

### Prepare CTF inputs

Step 1 reads the original profiles directly from `data/faithprofile_1021.jsonl`. Step 2 reads the numbered entries in `interaction_history_text`. To generate a counterfactual profile for each reversed history, run the following once with a new output path. Profiles that share an interaction history share one counterfactual profile.

```bash
python causal_faithfulness/baselines/generate_counterfactual_profiles.py --output counterfactual_profiles.jsonl
```

The script reverses the numbered entries of each history with the same functions that Step 2 uses and asks the model for a new profile. Re-run it with `--resume` to retry profiles that failed, or with `--indices_file ids.json` for a subset of profiles. Keep the output outside the repository: the counterfactual profiles are not part of the release.

### Run the three stages

The wrapper runs extraction, grounding and the alignment that gives the sensitivity score. For a small test, add `--max_users 5`. Use a new output directory for each input or model change.

```bash
B=causal_faithfulness/baselines
OUT=benchmark_results/ctf_output
python "$B/run_ctf_evaluation.py" --counterfactual_profiles counterfactual_profiles.jsonl --output_dir "$OUT" --concurrency 5
```

To resume grounding or scoring after extraction, add `--start_from_step 2 --resume` to the same command.

### Evaluate P4 and P5

The evaluator matches Step 3 results to release labels by `source_index`. The default rule takes, for each pattern, the share of the original profile's temporal claims that the grounder labelled with it, and raises it to the larger of the two conditions only when the profile is insensitive to reversal ($1-S_{\mathrm{sens}}$ above a threshold $\beta_k$). A profile is predicted P4 or P5 when its share exceeds a threshold $\tau_k$.

```bash
python "$B/eval_ctf_patterns.py" --ctf_results "$OUT/step3_ctf_scores.json"
python "$B/eval_ctf_patterns.py" --ctf_results "$OUT/step3_ctf_scores.json" --sweep
```

The thresholds `--gated_threshold_p4`, `--gated_threshold_p5`, `--gated_beta_p4` and `--gated_beta_p5` default to the values selected by 5-fold cross-validation on 241 short-history profiles of the release (TripAdvisor and Amazon Movies & TV, 80 of them labelled P4 or P5); re-select them once on a validation set before applying the rule to other test data. `--sweep` searches for the best thresholds and is meant for validation data only. The earlier scoring modes remain available with `--ablation validity_only|sensitivity_only|no_counterfactual|hybrid_p4valid`; the optional `--gt_from_ctf` flag reads the P4/P5 flags carried through from Step 1.

### Temporal judges

`temporal_judges.py` runs the three LLM judges of the P4/P5 comparison on the release profiles: Direct-Judge (one question), CoT-Judge (step-by-step reasoning, then the answer) and the temporal Step-Judge (claims verified against the whole history). Each writes a JSON file that `--evaluate` scores with the F1 of the positive class.

```bash
python "$B/temporal_judges.py" --methods direct cot step
python "$B/temporal_judges.py" --evaluate benchmark_results/temporal_judges/direct.json
```

### Baselines

All commands below use the release JSONL. Add `--dry_run` to test the data path without API calls, checkpoints, or GPU inference. The standalone StepJudge, PPL, MiniCheck and AlignScore scripts default to lenient labels. The examples use `--strict` for consistency with the unified runner.

PPL requires PyTorch, Transformers and Accelerate. MiniCheck and AlignScore require their respective packages and model weights. The standalone LLM judge evaluates up to 100 profiles by default. Use `--max_users 1021` for the full release.

```bash
# Small API evaluations
python run_benchmark.py --method llm --max_items 10
python run_benchmark.py --method stepjudge --max_items 10

# LLM-as-a-Judge baseline
python causal_faithfulness/baselines/llm_as_a_judge.py

# StepJudge baseline
python causal_faithfulness/baselines/step_judge_baseline.py --strict \
  --total_samples 200 --datasets TripAdvisor Yelp2019 \
  --pattern_balanced --concurrency 5

# PPL baseline
python causal_faithfulness/baselines/spirit_ppl_baseline.py --strict \
  --model_name gpt2 --threshold 15.0

# MiniCheck baseline
python causal_faithfulness/baselines/minicheck_baseline.py --strict \
  --model_name flan-t5-large --threshold 0.06

# AlignScore baseline
python causal_faithfulness/baselines/alignscore_baseline.py --strict \
  --ckpt_path ./AlignScore-base.ckpt --model roberta-base --threshold 0.5
```

### Offline tests

```bash
python -m unittest -v test_release
```

The tests use simulated model responses and verify the local release when the JSONL files are present.

## Project Structure

```text
FaithProfileBench/
├── causal_faithfulness/
│   └── baselines/          # CTF stages, evaluation scripts, and baselines
│       ├── openrouter_client.py               # Shared LLM client (OpenRouter)
│       ├── generate_counterfactual_profiles.py # Counterfactual profiles from reversed histories
│       └── temporal_judges.py                 # Direct / CoT / Step judges for P4 and P5
├── data/
│   ├── faithprofile_1021.jsonl  # 1,021 profiles with histories and labels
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
