<div align="center">
  <h1>FaithProfile-Bench<br>Evaluating Faithfulness in LLM-Generated User Profiles</h1>

  <a href="https://arxiv.org/abs/2612.28814">
    <img src="https://img.shields.io/badge/Paper-2612.28814-A42C25?style=for-the-badge&logo=arxiv&logoColor=white" alt="Paper on arXiv">
  </a>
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

- **Nov 2026** · FaithProfile-Bench has been accepted to the KDD 2027 Dataset and Benchmark Track.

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

The default model is `openai/gpt-4o`. The key is read from the environment only. The code refuses the placeholder `xxxx`, so a forgotten key fails before any request is sent. Pass another model with `--model` (for example `openai/gpt-4o-mini`).

## How to Run

### Test CTF on three profiles

Run the following blocks in the same Bash session from the repository root. The example selects one profile per dataset and sends review text to OpenRouter.

```bash
B=causal_faithfulness/baselines
OUT=benchmark_results/ctf_sample
MODEL=openai/gpt-4o
mkdir -p "$OUT"
echo '[0, 96, 171]' > "$OUT/ids.json"
python "$B/generate_counterfactual_profiles.py" --model "$MODEL" \
  --indices_file "$OUT/ids.json" --output "$OUT/counterfactual_profiles.jsonl"
```

The generator reverses and renumbers each history. Profiles with the same `history_id` share one generated profile. Add `--resume` to retry missing histories. For all 1,021 profiles, change `OUT` to a fresh directory and omit `--indices_file` from both generation and temporal judging. The wrapper's `--max_users` option limits scoring only after generation.

### Run the three stages

The wrapper matches counterfactual profiles to the original release by `source_index`. It runs claim extraction, grounding and temporal alignment on the matched profiles.

```bash
python "$B/run_ctf_evaluation.py" --model "$MODEL" \
  --counterfactual_profiles "$OUT/counterfactual_profiles.jsonl" \
  --output_dir "$OUT" --concurrency 5
```

To resume grounding and scoring after extraction, add `--start_from_step 2 --resume` to the same command. Use a fresh output directory whenever you change models or inputs.

### Evaluate P4 and P5

```bash
python "$B/eval_ctf_patterns.py" --ctf_results "$OUT/step3_ctf_scores.json"
```

The evaluator matches predictions to the release by `source_index`. It starts with the fraction of original claims flagged for each pattern. When `1 - S_sens` exceeds the pattern's gate, it uses the larger fraction across the original and reversed conditions. A fraction above the decision threshold predicts that pattern.

| Pattern | Decision threshold | Reversal gate |
|---|---|---|
| P4 | `--gated_threshold_p4 0.05` | `--gated_beta_p4 0.35` |
| P5 | `--gated_threshold_p5 0.15` | `--gated_beta_p5 0.70` |

The defaults come from five-fold cross-validation on 241 short-history TripAdvisor and Amazon Movies & TV profiles, including 80 with P4 or P5. Use `--sweep` only on validation results to tune decision thresholds with fixed gates. For ablations, pass one of `validity_only`, `sensitivity_only`, `no_counterfactual` or `hybrid_p4valid` to `--ablation`. Use `--gt_from_ctf` to read labels carried through from Step 1.

### Temporal judges

Run Direct-Judge, CoT-Judge and temporal Step-Judge on the same three IDs. The second command scores each prediction file locally and prints positive-class F1 for P4, P5 and their union.

```bash
python "$B/temporal_judges.py" --methods direct cot step --model "$MODEL" \
  --indices_file "$OUT/ids.json" --output_dir "$OUT/judges"
python "$B/temporal_judges.py" --evaluate \
  "$OUT/judges/direct.json" "$OUT/judges/cot.json" "$OUT/judges/step.json"
```

### Baselines

All commands below use the release JSONL. Add `--dry_run` to test the data path without API calls, checkpoints, or GPU inference. The standalone StepJudge, PPL, MiniCheck and AlignScore scripts default to lenient labels. The examples use `--strict` for consistency with the unified runner.

PPL requires PyTorch, Transformers and Accelerate. MiniCheck and AlignScore require their respective packages and model weights. The standalone LLM judge evaluates up to 100 profiles by default. Use `--max_users 1021` for the full release.

```bash
# Small API evaluations
python run_benchmark.py --method llm --model openai/gpt-4o --max_items 10
python run_benchmark.py --method stepjudge --model openai/gpt-4o --max_items 10

# LLM-as-a-Judge baseline
python causal_faithfulness/baselines/llm_as_a_judge.py --model openai/gpt-4o --max_users 10 --output_dir benchmark_results/judge

# StepJudge baseline
python causal_faithfulness/baselines/step_judge_baseline.py --strict \
  --total_samples 200 --datasets TripAdvisor Yelp2019 \
  --pattern_balanced --concurrency 5

# PPL baseline
python causal_faithfulness/baselines/spirit_ppl_baseline.py --strict \
  --model_name gpt2 --max_length 1024 --threshold 15.0

# MiniCheck baseline
python causal_faithfulness/baselines/minicheck_baseline.py --strict \
  --model_name flan-t5-large --threshold 0.06

# AlignScore baseline
python causal_faithfulness/baselines/alignscore_baseline.py --strict \
  --ckpt_path ./AlignScore-base.ckpt --model roberta-base --threshold 0.5
```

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

[FaithProfile-Bench on arXiv (2612.28814)](https://arxiv.org/abs/2612.28814)

```bibtex
@misc{chen2026faithprofilebenchbenchmarkingfaithfulnessllmgenerated,
  title={FaithProfile-Bench: Benchmarking Faithfulness in LLM-Generated Natural-Language User Profiles for Recommendation},
  author={Xiao Chen and Xiangmeng Wang and Haitao Li and Changyi Ma and Hongzhi Yin and Qing Li},
  year={2026},
  eprint={2612.28814},
  archivePrefix={arXiv},
  primaryClass={cs.IR},
  url={https://arxiv.org/abs/2612.28814},
}
```
