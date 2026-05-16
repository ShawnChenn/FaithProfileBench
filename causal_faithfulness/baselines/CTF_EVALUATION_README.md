# Counterfactual-based Temporal Faithfulness (CTF) Evaluation Framework

This framework implements a rigorous counterfactual-based evaluation methodology for assessing temporal faithfulness in LLM-generated user profiles, guided by the Causal Invariance principle.

## 📋 Overview

The framework consists of three core components that work together to evaluate whether generated profiles correctly capture temporal dynamics:

1. **Dynamic Preference Extractor** - Identifies temporally-ordered preference claims
2. **Temporal Fact Grounder** - Validates claims against interaction history
3. **Temporal Disorder Detector** - Computes temporal sensitivity via counterfactual comparison

## 🔬 Theoretical Foundation

### Causal Factor Faithfulness (Definition)

An NL user profile is **causally faithful** to temporal order if:

- **(i) Causal Sensitivity**: Intervening on temporal order changes the profile when order is causally relevant
  ```
  P_{order=original} ≠ P_{order=reversed}  (when order matters)
  ```

- **(ii) Causal Invariance**: Intervening on temporal order does NOT change the profile when order is causally irrelevant
  ```
  P_{order=original} = P_{order=reversed}  (when order doesn't matter)
  ```

### Evaluation Metrics

**S_valid** (Validity Score): Average grounding rate across original and counterfactual profiles
```
S_valid = 1/2 × (|V^ori|/|T^ori| + |V^cf|/|T^cf|)
```

**S_sens** (Sensitivity Score): Alignment between counterfactual and expected reversed sequence
```
S_sens = |SemanticAlign(V^cf, Rev(V^ori))| / |V^ori|
```

**S_CTF** (Overall CTF Score): Harmonic mean of validity and sensitivity
```
S_CTF = (2 × S_valid × S_sens) / (S_valid + S_sens)
```

## 📁 File Structure

```
baselines/
├── 1_dynamic_preference_extractor.py   # Step 1: Extract temporal claims
├── 2_temporal_fact_grounder.py         # Step 2: Ground claims against history
├── 3_temporal_disorder_detector.py     # Step 3: Compute sensitivity scores
├── run_ctf_evaluation.py               # Main pipeline script
└── CTF_EVALUATION_README.md            # This file
```

## 🚀 Quick Start

### Prerequisites

1. Original user profiles (from original interaction history)
2. Counterfactual profiles (generated from **reversed** interaction history)
3. Ground-truth interaction histories (JSONL format)

### Running the Complete Pipeline

```bash
python run_ctf_evaluation.py \
  --original_profiles ../user_profiles/amazon_profiles_gpt4o_V2.json \
  --counterfactual_profiles ../user_profiles/amazon_profiles_gpt4o_V2_counterfactual.json \
  --history ../datasets/Amazon/MoviesAndTV/train_with_labels_len70.jsonl \
  --output_dir ./ctf_results_gpt4o \
  --backend venus \
  --max_users 100
```

**Output files:**
- `step1_extracted_claims.json` - Temporal claims from both profile types
- `step2_grounded_claims.json` - Validated claims with grounding rates
- `step3_ctf_scores.json` - Final CTF scores with alignment details

## 📊 Step-by-Step Usage

### Step 1: Dynamic Preference Extractor

Extracts temporally-ordered preference claims from profiles.

```bash
python 1_dynamic_preference_extractor.py \
  --original ../user_profiles/amazon_profiles_original.json \
  --counterfactual ../user_profiles/amazon_profiles_counterfactual.json \
  --output extracted_claims.json \
  --backend venus \
  --max_users 100
```

**Output format:**
```json
{
  "user_id": "U001",
  "original": {
    "dynamic_claims": [
      "initially enjoyed action movies",
      "gradually shifted to documentaries",
      "recently developed interest in foreign films"
    ],
    "has_temporal_dynamics": true
  },
  "counterfactual": {
    "dynamic_claims": [...],
    "has_temporal_dynamics": true
  }
}
```

### Step 2: Temporal Fact Grounder

Validates claims against ground-truth interaction history.

```bash
python 2_temporal_fact_grounder.py \
  --extracted_claims extracted_claims.json \
  --history ../datasets/Amazon/MoviesAndTV/train_with_labels_len70.jsonl \
  --output grounded_claims.json \
  --backend venus \
  --max_users 100
```

**What it does:**
- Verifies each claim against history (existence + temporal alignment)
- Filters out hallucinated or temporally misaligned claims
- Computes grounding rate: `|validated_claims| / |total_claims|`

**Note:** For counterfactual profiles, history is **reversed** before validation to match the reversed generation context.

### Step 3: Temporal Disorder Detector

Computes temporal sensitivity via semantic alignment.

```bash
python 3_temporal_disorder_detector.py \
  --grounded_claims grounded_claims.json \
  --output ctf_scores.json \
  --backend venus \
  --max_users 100
```

**What it does:**
1. Reverses original grounded sequence: `Rev(V^ori)` → target
2. Aligns counterfactual sequence `V^cf` with target
3. Computes sensitivity: `|aligned_pairs| / |V^ori|`
4. Calculates final CTF score

## 🔧 Advanced Options

### Resume from Specific Step

If a step fails or you want to re-run from a checkpoint:

```bash
python run_ctf_evaluation.py \
  --original_profiles ... \
  --counterfactual_profiles ... \
  --history ... \
  --output_dir ./ctf_results \
  --start_from_step 2  # Skip step 1, start from step 2
```

### Using Different LLM Backends

**Venus backend (internal):**
```bash
--backend venus
```

**xdata backend:**
```bash
--backend xdata --model gpt-4.1
```

Available xdata models:
- `gpt-4.1`
- `gpt-4.1-nano`
- `gpt-4o`
- `deepseek-r1-ls-z2`

## 📈 Interpreting Results

### Score Interpretation

| Score Range | Interpretation |
|-------------|----------------|
| **S_valid** | |
| 0.8 - 1.0 | Highly grounded, minimal hallucination |
| 0.6 - 0.8 | Moderately grounded, some fabrication |
| 0.4 - 0.6 | Significant grounding issues |
| < 0.4 | Severe hallucination |
| **S_sens** | |
| 0.8 - 1.0 | Strong temporal sensitivity (responds correctly to order changes) |
| 0.6 - 0.8 | Moderate sensitivity |
| 0.4 - 0.6 | Weak sensitivity (poor temporal awareness) |
| < 0.4 | No temporal sensitivity (treats order as irrelevant) |
| **S_CTF** | |
| 0.8 - 1.0 | Excellent temporal faithfulness |
| 0.6 - 0.8 | Good temporal faithfulness |
| 0.4 - 0.6 | Fair temporal faithfulness |
| < 0.4 | Poor temporal faithfulness |

### Example Output

```json
{
  "user_id": "U001",
  "ctf_scores": {
    "S_valid": 0.8500,   // 85% of claims are grounded
    "S_sens": 0.7200,    // 72% alignment with reversed sequence
    "S_CTF": 0.7826      // Overall temporal faithfulness score
  }
}
```

## 🎯 Use Cases

1. **Model Comparison**: Compare temporal faithfulness across different LLMs
2. **Prompt Engineering**: Evaluate if prompts improve temporal awareness
3. **Debugging**: Identify specific temporal inconsistencies in profiles
4. **Dataset Analysis**: Understand which users/domains have stronger temporal signals

## ⚠️ Important Notes

### Generating Counterfactual Profiles

The counterfactual profiles MUST be generated from **chronologically reversed** interaction histories. Example:

**Original history:**
```
[Movie A (2020), Movie B (2021), Movie C (2022)]
```

**Reversed history (for counterfactual):**
```
[Movie C (2022), Movie B (2021), Movie A (2020)]
```

The profile generation prompt remains the same, but the input history order is reversed.

### Data Format Requirements

**Profile JSON format:**
```json
[
  {
    "user_id": "U001",
    "profile": "This user initially enjoyed..."
  },
  ...
]
```

**History JSONL format:**
```jsonl
{"user_id": "U001", "historyList": [...], "reviewList": [...], "ratingList": [...], "categoryList": [...]}
{"user_id": "U002", ...}
```

## 📚 Citation

If you use this framework, please cite:

```bibtex
@inproceedings{ctf2025,
  title={Counterfactual-based Temporal Faithfulness Evaluation for User Profiling},
  author={Your Name et al.},
  booktitle={Conference Name},
  year={2025}
}
```

## 🤝 Contributing

For questions or issues, please contact the authors or open an issue in the repository.

## 📄 License

[Your License Here]
