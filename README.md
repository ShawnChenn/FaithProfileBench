# FaithProfile-Bench

**Benchmarking Fine-Grained Faithfulness of Natural Language User Profiles for Sequential Recommendation**

---

## Data Release Note

This repository contains **sample data** for reproducibility verification. The full dataset — including all user profiles, interaction histories, and annotations — will be released **upon paper acceptance**.

Currently released:
- Sample adjudicated faithfulness annotations (30 profiles)
- CTF three-step pipeline code (fully functional)
- Benchmark result files

---

## Repository Structure

```
FaithProfile-Bench/
├── causal_faithfulness/
│   ├── baselines/                                    # CTF evaluation framework
│   │   ├── 1_dynamic_preference_extractor.py         # Step 1: Extract temporal claims
│   │   ├── 2_temporal_fact_grounder.py               # Step 2: Ground claims against history
│   │   ├── 3_temporal_disorder_detector.py           # Step 3: Compute CTF scores
│   │   ├── run_ctf_evaluation.py                     # One-click full pipeline
│   │   ├── eval_ctf_patterns.py                      # P4/P5 F1 evaluation
│   │   ├── eval_stepjudge.py                         # StepJudge baseline eval
│   │   ├── ctf_stepjudge_baseline.py                 # CTF StepJudge baseline
│   │   ├── step_judge_baseline.py                    # General StepJudge baseline
│   │   ├── step_judge_incremental.py                 # Incremental StepJudge
│   │   ├── llm_as_a_judge.py                         # LLM-as-a-judge baseline
│   │   ├── llm_utils.py                              # Shared LLM API helpers
│   │   ├── bench_data_loader.py                      # Data loading utility
│   │   ├── random_baseline.py                        # Random baseline
│   │   ├── alignscore_baseline.py                    # AlignScore baseline
│   │   ├── minicheck_baseline.py                     # MiniCheck baseline
│   │   ├── spirit_ppl_baseline.py                    # PPL-based baseline
│   │   ├── make_perturb_subset.py                    # Perturbation ablation subset
│   │   └── run_perturbation_ablation.py              # Perturbation ablation runner
│   └── original_history/                             # Sample interaction histories
├── data_json/
│   └── adjudicated_annotations.json                  # Gold-standard annotations (sample)
└── run_benchmark.py                                  # Unified benchmark runner
```

---

## CTF (Counterfactual-based Temporal Faithfulness) Evaluation

CTF is a three-step framework for evaluating temporal faithfulness in LLM-generated user profiles.

### Overview

| Step | Component | Description |
|------|-----------|-------------|
| 1 | **Dynamic Preference Extractor** | Extracts temporally-ordered preference claims (T^c) from original and counterfactual profiles |
| 2 | **Temporal Fact Grounder** | Validates claims against interaction history, producing grounded sequences (V^c) and event sequences (D^c) |
| 3 | **Temporal Sensitivity Evaluator** | Computes S_valid, S_sens, and S_CTF via counterfactual alignment |

### Prerequisites

- Original user profiles (generated from original interaction history)
- Counterfactual profiles (generated from **chronologically reversed** interaction history)
- Ground-truth interaction histories (JSONL format)
- LLM API access — set via environment variables:
  ```bash
  export VENUS_TOKEN="your-token-here"    # For Venus API backend
  export XDATA_SECRET="your-secret-here"  # For xdata API backend
  ```

### Quick Start: One-Command Pipeline

```bash
python causal_faithfulness/baselines/run_ctf_evaluation.py \
  --original_profiles original_profiles.json \
  --counterfactual_profiles counterfactual_profiles.json \
  --history datasets/TripAdvisor/train_with_labels_len70.jsonl \
  --output_dir benchmark_results/ctf_output \
  --backend venus \
  --concurrency 5 \
  --resume
```

### Step-by-Step Execution

**Step 1: Extract temporal claims**

```bash
python causal_faithfulness/baselines/1_dynamic_preference_extractor.py \
  --original original_profiles.json \
  --counterfactual counterfactual_profiles.json \
  --output benchmark_results/step1_extracted_claims.json \
  --backend venus
```

**Step 2: Ground claims against history**

```bash
python causal_faithfulness/baselines/2_temporal_fact_grounder.py \
  --extracted_claims benchmark_results/step1_extracted_claims.json \
  --output benchmark_results/step2_grounded_claims.json \
  --backend venus \
  --concurrency 5 \
  --resume
```

**Step 3: Compute temporal sensitivity & CTF scores**

```bash
python causal_faithfulness/baselines/3_temporal_disorder_detector.py \
  --grounded_claims benchmark_results/step2_grounded_claims.json \
  --output benchmark_results/step3_ctf_scores.json \
  --backend venus \
  --concurrency 5 \
  --resume
```

### P4/P5 Pattern Evaluation

After Step 3, evaluate pattern-level detection performance:

```bash
# Evaluate with fixed thresholds
python causal_faithfulness/baselines/eval_ctf_patterns.py \
  --ctf_results benchmark_results/step3_ctf_scores.json \
  --gt_from_ctf \
  --ablation hybrid_p4valid \
  --threshold_p4 0.51 --threshold_p5 0.67

# Sweep thresholds for optimal F1
python causal_faithfulness/baselines/eval_ctf_patterns.py \
  --ctf_results benchmark_results/step3_ctf_scores.json \
  --gt_from_ctf --sweep
```

### Baselines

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

---

## Annotation Data Format

The `adjudicated_annotations.json` file contains gold-standard faithfulness labels:

```json
{
  "metadata": {},
  "results": [
    {
      "user_id": "...",
      "dataset": "TripAdvisor",
      "profiling_model": "GPT-4o",
      "adjudicated_annotation": {
        "binary_label": "unfaithful",
        "is_faithful": false,
        "patterns": {
          "pattern_1_unsupported_content_hallucination": false,
          "pattern_2_behavioral_overgeneralization": true,
          "pattern_3_unsupported_attribution": false,
          "pattern_4_temporal_event_distortion": false,
          "pattern_5_unsupported_temporal_evolution": true
        },
        "faithfulness_score": 0.72,
        "faithfulness_level": "partially_faithful"
      }
    }
  ]
}
```

**Pattern taxonomy:**
- **P1**: Unsupported Content Hallucination
- **P2**: Behavioral Overgeneralization
- **P3**: Unsupported Attribution
- **P4**: Temporal Event Distortion
- **P5**: Unsupported Temporal Evolution

---

## Citation

If you use this benchmark, please cite:

```bibtex
@inproceedings{faithprofilebench2026,
  title={FaithProfile-Bench: Benchmarking Fine-Grained Faithfulness of Natural Language User Profiles for Sequential Recommendation},
  author={},
  booktitle={},
  year={2026}
}
```

---

## License

This project is licensed under the terms of the LICENSE file.
\"# FT\" 
