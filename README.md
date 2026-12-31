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

**FaithProfile-Bench** checks whether an LLM-generated user profile is supported by the user's interaction history. The benchmark covers **1,021 profiles** from **10 models** across **3 review datasets**.

## News

- **Dec 2026** · The [paper](https://arxiv.org/abs/2612.28814) and [dataset](https://huggingface.co/datasets/chrisCCC/FaithProfile) are available.
- **Nov 2026** · FaithProfile-Bench has been accepted to the KDD 2027 Dataset and Benchmark Track.

## Error patterns

| ID | Pattern | Example of an unsupported claim |
|:---:|---|---|
| P1 | Unsupported content hallucination | The profile mentions a spa visit that never appears in the reviews. |
| P2 | Behavioral overgeneralization | One positive review of a resort becomes “always chooses resorts.” |
| P3 | Unsupported attribution | The profile says the user booked a hotel for its location, although the review gives no reason. |
| P4 | Temporal event distortion | The profile places a city stay before a beach trip when the history shows the reverse. |
| P5 | Unsupported temporal evolution | The opening example claims a complete shift to Philadelphia despite continued visits to South Jersey. |

## Dataset

TripAdvisor contributes 436 profiles, Yelp2019 404, and Amazon Movies & TV 181. See the [data card](DATA_CARD.md) for models and source terms.

| File | Contents |
|---|---|
| [faithprofile_1021.jsonl](data/faithprofile_1021.jsonl) | Profiles, interaction histories, labels and scores |
| [final_labels.csv](data/final_labels.csv) | Binary labels, P1–P5 flags, severity and score sources |
| `data/evidence.jsonl` (optional, separate download) | Flagged claims and review excerpts by annotation round |

Join files by `source_index`. Profiles with the same `history_id` share a history. Keep them together if you create development and test splits.

## Installation

Use Python 3.10 or later. The shell examples use Bash.

```bash
git clone https://github.com/ShawnChenn/FaithProfileBench.git
cd FaithProfileBench
python -m venv .venv
source .venv/bin/activate
python -m pip install requests numpy scikit-learn
```

## Quick Start

Run from the repository root. These commands require no API key.

```bash
python run_benchmark.py --method random
python run_benchmark.py --method majority
python run_benchmark.py --method eval --eval_predictions benchmark_results/random_preds.json
```

Results go to `benchmark_results/`. The runner uses `binary_label` by default (30 faithful profiles). Add `--lenient` to include mostly faithful profiles (275 total).

## OpenRouter

LLM methods send profile or review text to [OpenRouter](https://openrouter.ai). Set your key in the current shell.

```bash
export OPENROUTER_API_KEY="xxxx"  # Replace xxxx with your key
```

## Counterfactual-based Temporal Faithfulness (CTF)

CTF compares profiles generated from the same interactions in chronological and reversed order. It extracts temporal claims, checks them against each history and scores how they respond to reversal. **S<sub>CTF</sub> = S<sub>valid</sub> × S<sub>sens</sub>**.

### Run a three-profile example

```bash
B=causal_faithfulness/baselines
OUT=benchmark_results/ctf_sample
MODEL=openai/gpt-4o
mkdir -p "$OUT"
echo '[0, 92, 171]' > "$OUT/ids.json"

python "$B/generate_counterfactual_profiles.py" --model "$MODEL" \
  --indices_file "$OUT/ids.json" --output "$OUT/counterfactual_profiles.jsonl"
python "$B/run_ctf_evaluation.py" --model "$MODEL" \
  --counterfactual_profiles "$OUT/counterfactual_profiles.jsonl" \
  --output_dir "$OUT" --concurrency 5
python "$B/eval_ctf_patterns.py" --ctf_results "$OUT/step3_ctf_scores.json"
```

For the full release, use a fresh output directory and omit `--indices_file` from generation and judging.

CTF computes P4 and P5 predictions before reading `final_labels.csv`. For held-out evaluation, use histories outside the 241-profile calibration cohort.

### Temporal judges

Compare Direct, CoT and Step judges on the same IDs in the same shell.

```bash
python "$B/temporal_judges.py" --methods direct cot step --model "$MODEL" \
  --indices_file "$OUT/ids.json" --output_dir "$OUT/judges"
python "$B/temporal_judges.py" --evaluate \
  "$OUT/judges/direct.json" "$OUT/judges/cot.json" "$OUT/judges/step.json"
```

## Baselines

Add `--dry_run` to check inputs without inference. PPL needs PyTorch, Transformers and Accelerate. MiniCheck and AlignScore require their respective packages and checkpoints.

```bash
# Small API evaluations
python run_benchmark.py --method llm --model openai/gpt-4o --max_items 10
python run_benchmark.py --method stepjudge --model openai/gpt-4o --max_items 10

# LLM-as-a-Judge baseline
python causal_faithfulness/baselines/llm_as_a_judge.py --model openai/gpt-4o --max_users 10 --output_dir benchmark_results/judge

# StepJudge baseline
python causal_faithfulness/baselines/step_judge_baseline.py --strict \
  --total_samples 10 --concurrency 5

# PPL baseline
python causal_faithfulness/baselines/spirit_ppl_baseline.py --strict \
  --model_name gpt2 --max_length 1024

# MiniCheck baseline
python causal_faithfulness/baselines/minicheck_baseline.py --strict \
  --model_name flan-t5-large

# AlignScore baseline
python causal_faithfulness/baselines/alignscore_baseline.py --strict \
  --ckpt_path ./AlignScore-base.ckpt --model roberta-base
```

## Citation

[FaithProfile-Bench on arXiv (2612.28814)](https://arxiv.org/abs/2612.28814)

```bibtex
@article{chen2026faithprofile,
  title={FaithProfile-Bench: Benchmarking Faithfulness in LLM-Generated Natural-Language User Profiles for Recommendation},
  author={Chen, Xiao and Wang, Xiangmeng and Li, Haitao and Ma, Changyi and Yin, Hongzhi and Li, Qing},
  journal={arXiv preprint arXiv:2612.28814},
  year={2026}
}
```
