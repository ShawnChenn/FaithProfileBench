#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Counterfactual-based Temporal Faithfulness (CTF) Evaluation Pipeline

This script runs the complete 3-step evaluation framework:
1. Dynamic Preference Extractor
2. Temporal Fact Grounder  
3. Temporal Disorder Detector

Usage:
    python run_ctf_evaluation.py \
        --original_profiles ../user_profiles/amazon_profiles_original.json \
        --counterfactual_profiles ../user_profiles/amazon_profiles_counterfactual.json \
        --history ../datasets/Amazon/MoviesAndTV/train_with_labels_len70.jsonl \
        --output_dir ./ctf_results \
        --backend api_a \
        --max_users 100
"""

import argparse
import json
import os
import sys
from pathlib import Path

# Import the three components
sys.path.append(str(Path(__file__).parent))
from importlib import import_module

# Import step modules
step1 = import_module("1_dynamic_preference_extractor")
step2 = import_module("2_temporal_fact_grounder")
step3 = import_module("3_temporal_disorder_detector")


def run_ctf_pipeline(
    original_profiles: str,
    counterfactual_profiles: str,
    history: str,
    output_dir: str,
    backend: str = "api_a",
    model: str = "gpt-4.1",
    max_users: int = None,
    start_from_step: int = 1,
    concurrency: int = 1,
    resume: bool = False,
):
    """
    Run the complete CTF evaluation pipeline.
    
    Args:
        original_profiles: Path to original profiles JSON
        counterfactual_profiles: Path to counterfactual profiles JSON
        history: Path to interaction history JSONL
        output_dir: Directory to save all outputs
        backend: "api_a" or "api_b"
        model: Model name for the LLM API
        max_users: Maximum number of users to process
        start_from_step: Start from step 1, 2, or 3 (for resuming)
    """
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Define intermediate file paths
    extracted_claims_path = os.path.join(output_dir, "step1_extracted_claims.json")
    grounded_claims_path = os.path.join(output_dir, "step2_grounded_claims.json")
    final_results_path = os.path.join(output_dir, "step3_ctf_scores.json")
    
    print("="*70)
    print(" Counterfactual-based Temporal Faithfulness (CTF) Evaluation Pipeline")
    print("="*70)
    print(f"Original profiles:       {original_profiles}")
    print(f"Counterfactual profiles: {counterfactual_profiles}")
    print(f"History:                 {history}")
    print(f"Output directory:        {output_dir}")
    print(f"Backend:                 {backend}")
    print(f"Model:                   {model}")
    print(f"Max users:               {max_users}")
    print(f"Start from step:         {start_from_step}")
    print("="*70)
    
    # Step 1: Dynamic Preference Extractor
    if start_from_step <= 1:
        print("\n" + "="*70)
        print("STEP 1: Dynamic Preference Extractor")
        print("="*70)
        print("Extracting temporal preference claims from profiles...")
        
        step1.process_profile_pairs(
            original_profiles_path=original_profiles,
            counterfactual_profiles_path=counterfactual_profiles,
            output_path=extracted_claims_path,
            backend=backend,
            model=model,
            max_users=max_users
        )
        
        print(f"\n✓ Step 1 complete. Results saved to: {extracted_claims_path}")
    else:
        print(f"\n⊙ Skipping Step 1. Using existing: {extracted_claims_path}")
    
    # Step 2: Temporal Fact Grounder
    if start_from_step <= 2:
        print("\n" + "="*70)
        print("STEP 2: Temporal Fact Grounder")
        print("="*70)
        print("Grounding claims against interaction history...")
        
        step2.process_extracted_claims(
            extracted_claims_path=extracted_claims_path,
            history_path=history,
            output_path=grounded_claims_path,
            backend=backend,
            model=model,
            max_users=max_users,
            concurrency=concurrency,
            resume=resume,
        )
        
        print(f"\n✓ Step 2 complete. Results saved to: {grounded_claims_path}")
    else:
        print(f"\n⊙ Skipping Step 2. Using existing: {grounded_claims_path}")
    
    # Step 3: Temporal Disorder Detector
    if start_from_step <= 3:
        print("\n" + "="*70)
        print("STEP 3: Temporal Disorder Detector")
        print("="*70)
        print("Computing temporal sensitivity and CTF scores...")
        
        step3.process_grounded_claims(
            grounded_claims_path=grounded_claims_path,
            output_path=final_results_path,
            backend=backend,
            model=model,
            max_users=max_users,
            concurrency=concurrency,
            resume=resume,
        )
        
        print(f"\n✓ Step 3 complete. Results saved to: {final_results_path}")
    else:
        print(f"\n⊙ Skipping Step 3. Using existing: {final_results_path}")
    
    # Print final summary
    print("\n" + "="*70)
    print("PIPELINE COMPLETE")
    print("="*70)
    
    # Load and display final statistics
    if os.path.exists(final_results_path):
        with open(final_results_path, 'r', encoding='utf-8') as f:
            results = json.load(f)
        
        # Separate scored vs abstained
        scored = [r for r in results if not r.get('ctf_scores', {}).get('abstain', False)]
        abstained = [r for r in results if r.get('ctf_scores', {}).get('abstain', False)]
        
        # ρ_cov: temporal-claim coverage
        n_total = len(results)
        n_covered = sum(
            1 for r in results
            if r.get('original', {}).get('num_events', 0) > 0
            and r.get('counterfactual', {}).get('num_events', 0) > 0
        )
        rho_cov = n_covered / n_total if n_total > 0 else 0.0
        
        print(f"\nFinal Statistics:")
        print(f"  Total profiles:           {n_total}")
        print(f"  Scored (non-abstain):     {len(scored)}")
        print(f"  Abstained:                {len(abstained)}")
        print(f"  ρ_cov (coverage):         {rho_cov:.4f}")
        
        if scored:
            s_valid_scores = [r['ctf_scores']['S_valid'] for r in scored]
            s_sens_scores = [r['ctf_scores']['S_sens'] for r in scored]
            s_ctf_scores = [r['ctf_scores']['S_CTF'] for r in scored]
            
            print(f"\n  Scored Profiles ({len(scored)} users):")
            print(f"    S_valid (Factual Validity):      {sum(s_valid_scores)/len(s_valid_scores):.4f} ± {_std(s_valid_scores):.4f}")
            print(f"    S_sens (Temporal Sensitivity):    {sum(s_sens_scores)/len(s_sens_scores):.4f} ± {_std(s_sens_scores):.4f}")
            print(f"    S_CTF (= S_valid × S_sens):      {sum(s_ctf_scores)/len(s_ctf_scores):.4f} ± {_std(s_ctf_scores):.4f}")
    
    print(f"\nAll outputs saved in: {output_dir}")
    print("="*70)


def _std(values):
    """Calculate standard deviation."""
    if len(values) <= 1:
        return 0.0
    mean = sum(values) / len(values)
    variance = sum((x - mean) ** 2 for x in values) / (len(values) - 1)
    return variance ** 0.5


# ──────────────────── CLI ────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Counterfactual-based Temporal Faithfulness Evaluation Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Example usage:
  python run_ctf_evaluation.py \\
    --original_profiles ../user_profiles/amazon_profiles_gpt4o_V2.json \\
    --counterfactual_profiles ../user_profiles/amazon_profiles_gpt4o_V2_counterfactual.json \\
    --history ../datasets/Amazon/MoviesAndTV/train_with_labels_len70.jsonl \\
    --output_dir ./ctf_results_gpt4o \\
    --backend api_a \\
    --max_users 100

Resume from a specific step:
  python run_ctf_evaluation.py \\
    --original_profiles ... \\
    --counterfactual_profiles ... \\
    --history ... \\
    --output_dir ./ctf_results_gpt4o \\
    --start_from_step 2
        """
    )
    
    parser.add_argument("--original_profiles", type=str, required=True,
                        help="Path to original profiles JSON")
    parser.add_argument("--counterfactual_profiles", type=str, required=True,
                        help="Path to counterfactual profiles JSON (with reversed history)")
    parser.add_argument("--history", type=str, required=True,
                        help="Path to interaction history JSONL")
    parser.add_argument("--output_dir", type=str, required=True,
                        help="Directory to save all output files")
    parser.add_argument("--backend", type=str, default="api_a", choices=["api_a", "api_b"],
                        help="LLM backend (default: api_a)")
    parser.add_argument("--model", type=str, default="gpt-4.1",
                        help="Model name for API-B backend (default: gpt-4.1)")
    parser.add_argument("--max_users", type=int, default=None,
                        help="Maximum number of users to process (default: all)")
    parser.add_argument("--start_from_step", type=int, default=1, choices=[1, 2, 3],
                        help="Start from step 1, 2, or 3 (for resuming, default: 1)")
    parser.add_argument("--concurrency", type=int, default=1,
                        help="Number of concurrent LLM workers for steps 2/3 (default: 1)")
    parser.add_argument("--resume", action="store_true",
                        help="Resume by skipping users already present in step2/step3 outputs")
    
    args = parser.parse_args()
    
    run_ctf_pipeline(
        original_profiles=args.original_profiles,
        counterfactual_profiles=args.counterfactual_profiles,
        history=args.history,
        output_dir=args.output_dir,
        backend=args.backend,
        model=args.model,
        max_users=args.max_users,
        start_from_step=args.start_from_step,
        concurrency=args.concurrency,
        resume=args.resume,
    )
