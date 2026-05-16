# EMNLP Long Paper Main Revision Plan for FaithProfile-Bench

> Goal: maximize the chance of moving the paper from ARR Findings-level feedback to an EMNLP long paper main-track submission within 10 days. No revision can guarantee acceptance, but the plan below targets exactly the failure modes raised by the reviewers: benchmark validity, annotation transparency, evaluator rigor, CTF validation, downstream implications, and scope/generalization.

## 0. Current Reviewer Signal

The paper is not being rejected for lack of novelty. Reviewers generally recognize:

- the problem is important and well motivated;
- FaithProfile-Bench is a useful first benchmark;
- the fine-grained taxonomy is practically meaningful;
- utility--faithfulness misalignment is interesting;
- temporal unfaithfulness is a real gap;
- CTF is promising but under-validated.

The paper is being held back because reviewers see it as a **strong first benchmark / prototype**, not yet a **main-track-level benchmark + method paper**. The revision must therefore convert the paper from:

> “interesting benchmark idea with limited validation”

into:

> “carefully validated benchmark, transparent annotation artifact, and temporally targeted evaluator with actionable downstream implications.”

## 1. Highest-Priority Changes

### P0 — Must fix before EMNLP submission

| Weakness | Strongest fix | Why it matters |
|---|---|---|
| Benchmark scale/release unclear | Add an explicit artifact commitment and release package: data schema, labels, evidence spans, prompts, code, license, privacy filtering, and splits | Benchmark papers are judged heavily on usability and reproducibility |
| Annotation pipeline unclear | Add a full annotation-protocol table: pre-annotation LLMs, expert-audited count, from-scratch count, excluded cases, adjudication, expert qualifications, per-pattern agreement | Directly answers the strongest validity critique |
| Binary label too coarse | Promote existing pattern severity into a structured label layer; report severity distribution and severity-weighted score | Turns a weakness into a contribution without changing the benchmark core |
| Evaluation protocol underspecified | Add thresholding/validation protocol, macro-F1 as primary metric, AUROC/AUPRC, balanced accuracy, confidence intervals, and threshold sensitivity | Removes “under-specified evaluator” concern |
| CTF weakly validated | Add CTF ablations, cost/runtime, error analysis, and perturbation variants | Needed to upgrade CTF from idea to validated method |
| Downstream implications unclear | Add a lightweight profile-repair or profile-filtering experiment showing faithfulness improves robustness/trust without catastrophic utility loss | Addresses practical impact and main-track relevance |

### P1 — Strongly recommended if time allows

| Weakness | Suggested fix |
|---|---|
| Observed history vs latent preference | Reframe the task as “observed-evidence summarization faithfulness,” not latent preference recovery; add formal scope paragraph in Introduction and Problem Formulation |
| Taxonomy incomplete | Explicitly separate faithfulness from completeness/specificity; add a small auxiliary omission/under-specification audit on 100 examples |
| Generalization beyond long review-rich users | Add a short-history / evidence-ablated stress test: 20/40/70 interactions or review-stripped histories |
| Baselines not task-matched | Add stronger long-context LLM judges and a temporal-aware non-counterfactual decomposition baseline |
| Safe under-generation | Add temporal-claim coverage metric and clarify that no temporal claim is not labeled as temporal disorder; report coverage separately |

## 2. Paper Repositioning

### Recommended core claim

Do **not** sell the paper as “solving user profile faithfulness.” Sell it as:

> We introduce the first evidence-grounded benchmark for evaluating whether natural-language user profiles faithfully summarize observable sequential behavior, and we show that temporal claims require dedicated counterfactual sensitivity tests beyond generic fact-checking.

This framing avoids the latent-preference trap and emphasizes an NLP evaluation contribution.

### Recommended title direction

Current title is good but slightly benchmark-only. If changing, consider:

1. **FaithProfile-Bench: Evaluating Evidence-Grounded Faithfulness of Natural Language User Profiles**
2. **FaithProfile-Bench: Fine-Grained and Temporal Faithfulness Evaluation for Natural Language User Profiles**
3. **When Useful Profiles Hallucinate: Benchmarking Faithfulness of Natural Language User Profiles for Sequential Recommendation**

For EMNLP, option 2 is safest. Option 3 is more memorable but less formal.

### Revised contribution bullets

Use four contributions, not three:

1. **Task formulation.** We formalize observed-evidence profile faithfulness as an instance-level and pattern-level evaluation task for natural-language user profiles.
2. **Benchmark.** We construct FaithProfile-Bench, an expert-verified benchmark with binary labels, five unfaithfulness patterns, severity annotations, and evidence rationales across three domains and multiple profiling LLMs.
3. **Empirical findings.** We show that recommendation utility and profile faithfulness diverge, and that generic faithfulness evaluators fail particularly on dynamic temporal errors.
4. **Temporal evaluator.** We propose CTF, a counterfactual temporal sensitivity evaluator, and validate it through ablations, perturbation studies, cost analysis, and error diagnosis.

## 3. Experiment Additions Ranked by Acceptance Impact

### Experiment 1 — Annotation transparency + reliability table

**Impact:** Very high.  
**Cost:** Low.  
**Target reviewer concerns:** nKLH W1/W2, BcGY W1/W4.

Add a table like:

| Split / source | Count | Human process | Included? |
|---|---:|---|---|
| LLM-disagreement cases | 446 | two experts label from scratch | yes |
| High-confidence LLM agreement, audited | 137 | sampled and expert-audited | yes |
| High-confidence LLM agreement, not audited | N | excluded | no |
| Ambiguous after adjudication | N | discarded | no |

Also add:

- per-pattern Cohen’s kappa;
- binary-label Cohen’s kappa;
- evidence-span agreement, if available;
- expert qualifications;
- annotation time estimate;
- exact rule for faithful/unfaithful label;
- whether annotators saw LLM labels (state “no” clearly);
- whether LLM evidence was only consulted after independent judgment.

**Critical correction:** ensure the paper consistently reports the same total count. The review says 583, the current extracted manuscript/repo repeatedly shows 532. This inconsistency is dangerous. Pick the final count and propagate everywhere.

### Experiment 2 — Severity-aware faithfulness analysis

**Impact:** Very high.  
**Cost:** Low to medium, because `merged_all_pattern_judged.json` already has `severity` fields.

Add a structured target:

- Binary faithfulness: `is_faithful`.
- Pattern labels: P1--P5.
- Severity: 0--3 per pattern.
- Profile severity score, for example:

```text
S_sev = sum_i severity_i / 15
F_sev = 1 - S_sev
```

Report:

- severity distribution by pattern;
- mean severity by profiling model;
- severity-weighted ranking of models;
- whether utility correlates more strongly with binary faithfulness or severity-weighted faithfulness;
- examples separating mild exaggeration from severe hallucination.

This directly answers “binary is too coarse” without redesigning the benchmark.

### Experiment 3 — Threshold and calibration protocol

**Impact:** Very high.  
**Cost:** Medium.

For AlignScore, MiniCheck, PPL, and CTF continuous scores:

- Report default threshold results.
- Report validation-tuned threshold results using a fixed dev split.
- Add AUROC and AUPRC, because threshold-free metrics are robust under imbalance.
- Add balanced accuracy and macro-F1.
- Add 95% bootstrap confidence intervals over users.
- Add threshold sensitivity curves in appendix.

Suggested split:

```text
70/15/15 stratified by dataset and binary label
or
leave-one-domain-out for robustness if sample count is too small
```

If 10 days is tight, do:

- default threshold table in main;
- tuned threshold + AUROC/AUPRC in appendix.

### Experiment 4 — Stronger and task-matched baselines

**Impact:** Very high.  
**Cost:** Medium to high depending on API.

Add at least two of these:

1. **Long-context LLM judge baseline.** Use GPT-4.1 / Claude / DeepSeek-V3.1 with the exact pattern rubric. You already have `our_data/all_rejudge_prompts.jsonl` and `collect_results.py` for this.
2. **Temporal-aware LLM judge without counterfactual.** Same decomposition as CTF but only original-history extraction + grounding, no reverse intervention. This isolates the value of counterfactual sensitivity.
3. **Claim-level retrieval + judge.** Extract atomic claims from the profile, retrieve top-k evidence from history, then judge support. This is a stronger task-matched factuality baseline than AlignScore/MiniCheck.
4. **Majority-label and prior baseline.** Because the dataset is imbalanced, include this to show macro-F1 is meaningful.

Minimum main-paper table:

| Method | Uses full history | Claim-level | Temporal-aware | Counterfactual | Macro-F1 | AUROC | κ | Cost |
|---|---|---|---|---|---:|---:|---:|---:|
| Majority | no | no | no | no | ... | ... | ... | 0 |
| AlignScore | partial | no | no | no | ... | ... | ... | low |
| MiniCheck | partial | sentence | no | no | ... | ... | ... | medium |
| LLM-as-Judge | yes | no | weak | no | ... | ... | ... | medium |
| Temporal Decomp. | yes | yes | yes | no | ... | ... | ... | high |
| CTF | yes | yes | yes | yes | ... | ... | ... | high |

### Experiment 5 — CTF ablation study

**Impact:** Very high.  
**Cost:** Medium.

Ablate:

| Variant | Purpose |
|---|---|
| Full CTF | complete method |
| w/o counterfactual | tests whether gains come from reversal |
| w/o claim extraction | tests dynamic-claim isolation |
| w/o grounding | tests evidence validation |
| w/o semantic alignment | tests paraphrase-robust temporal matching |
| rule-based alignment | tests whether LLM alignment is needed |
| random/identity counterfactual | controls for perturbation specificity |

The most important number is not just that Full CTF is best, but that **w/o counterfactual drops** while keeping the extraction/grounding/alignment pipeline. That isolates the counterfactual contribution.

### Experiment 6 — Perturbation variants beyond full reversal

**Impact:** High.  
**Cost:** Medium.

Reviewer nKLH specifically asked whether full sequence reversal is enough. Add 2--3 perturbations:

1. **Full reversal**: current CTF.
2. **Block reversal**: split history into early/mid/late thirds and reverse blocks, preserving within-block order.
3. **Local swap**: swap adjacent temporal windows, e.g., early and mid.
4. **Recency truncation / prefix-suffix swap**: move recent 20 interactions to front.

Report whether CTF conclusions are robust.

If too expensive, do this on a 60--100 profile subset and label it “perturbation robustness analysis.”

### Experiment 7 — Downstream profile repair/filtering

**Impact:** Very high for EMNLP main.  
**Cost:** Medium.

Reviewer mKoF’s biggest issue is that the benchmark is not connected to actual recommendation decisions. Add one pragmatic experiment.

#### Option A: Profile filtering

Use existing profiles as recommender inputs. Compare:

- all profiles;
- only high-faithfulness profiles;
- only low-faithfulness profiles;
- CTF-filtered temporal-faithful profiles.

Report NDCG@10 / Recall@10 and maybe robustness to temporal perturbation.

Claim to support:

> Faithfulness is not a replacement for utility, but a complementary reliability axis. High-utility profiles can be unfaithful; filtering or repairing unfaithful profiles improves robustness/trust signals with limited utility loss.

#### Option B: Profile repair

For profiles labeled unfaithful, ask an LLM to revise the profile using explicit grounding constraints:

```text
Rewrite the profile so every claim is supported by the interaction history. Remove unsupported preferences and temporal trends. Preserve useful recommendation-relevant preferences when grounded.
```

Then evaluate:

- faithfulness before vs after repair;
- recommendation utility before vs after repair;
- profile length / compression;
- temporal error reduction.

This is a strong “actionability” story:

> FaithProfile-Bench is not only diagnostic; its labels and evidence can guide profile repair.

This can be done on a subset if time is short.

### Experiment 8 — Short-history / evidence-ablated generalization

**Impact:** Medium-high.  
**Cost:** Medium.

Create controlled variants:

- `H_20`: first/last 20 interactions;
- `H_40`: first/last 40 interactions;
- `H_70`: original full history;
- `title+rating only`: remove reviews;
- `title only` or `implicit-like`: remove ratings/reviews.

Then run profile generation and evaluation on a small stratified subset, e.g., 30 users per dataset.

This answers:

- Can the benchmark generalize beyond long, review-rich users?
- Does temporal faithfulness become harder with less evidence?
- Are temporal claims less common when evidence is sparse?

Important: frame it as a **stress test**, not a full new benchmark.

### Experiment 9 — Safe under-generation / temporal claim coverage

**Impact:** Medium.  
**Cost:** Low.

Reviewer asked whether models that avoid temporal claims are unfairly penalized.

Add two metrics:

- `Temporal Claim Coverage`: fraction of profiles containing at least one dynamic temporal claim.
- `Temporal Error Rate Conditional on Claim`: P4/P5 rate among profiles with temporal claims.

Then state:

- absence of temporal claims is not labeled as P4/P5;
- CTF evaluates the dynamic claims that are actually present;
- safe under-generation may reduce diagnostic coverage, so coverage should be reported separately.

This is a clean fix.

### Experiment 10 — Auxiliary taxonomy-scope audit

**Impact:** Medium.  
**Cost:** Low.

Do not expand the main taxonomy unless you can annotate it cleanly. Instead, add a 100-sample auxiliary audit for:

- omission;
- under-specification;
- over-compression;
- confidence miscalibration.

Report that these are related but distinct from faithfulness. This neutralizes the “taxonomy incomplete” critique without destabilizing the main benchmark.

## 4. Writing Revisions by Section

### Abstract

Make the abstract more concrete and less vague. Include:

- exact benchmark size;
- number of domains/models;
- expert verification;
- evidence rationales / severity labels;
- temporal unfaithfulness finding;
- best CTF improvement;
- artifact release.

Avoid overclaiming “causal” unless tied specifically to input intervention.

### Introduction

Add a paragraph early:

> We evaluate whether a profile is faithful to the observed interaction evidence, not whether it recovers the user’s latent preference. This distinction is crucial because latent preferences are unobserved and shaped by exposure, ranking policies, and context. Our benchmark targets the measurable summarization faithfulness of the profile representation that downstream recommenders consume.

Add a reviewer-proof claim:

> A recommender may benefit from a profile that is predictive but unfaithful; however, such profiles can misrepresent users, obscure system behavior, and propagate hallucinated preferences. Therefore, faithfulness should be evaluated as a complementary reliability axis rather than as a replacement for ranking utility.

### Problem Formulation

Add a formal distinction:

- `H_u`: observed history.
- `z_u`: latent preference, unobserved.
- `P_u`: natural-language profile summarizing `H_u`.

State that FaithProfile-Bench evaluates `P_u ⫫ unsupported claims | H_u`, not `P_u = z_u`.

### Dataset / Annotation

Add a full data card style subsection:

- source datasets;
- filtering criteria;
- profile generators;
- annotation labels;
- severity labels;
- evidence spans;
- annotator process;
- privacy and sensitive attribute handling;
- release format.

Main table should include:

| Dataset | Users | Profiles | Avg history tokens | Faithful | Unfaithful | P1 | P2 | P3 | P4 | P5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|

### Benchmark Evaluation

Update method table to show capability mismatch:

| Evaluator | Uses long context | Claim-level | Temporal-order aware | Pattern outputs | Continuous score | Cost |
|---|---|---|---|---|---|---|

This preempts “baselines are not task-matched” by making it a studied point.

### CTF Section

Rename from “causal” heavy wording to:

> Counterfactual Temporal Faithfulness (CTF)

Use causal language carefully:

- “counterfactual temporal intervention” is okay;
- “causal factor faithfulness” may be okay if formally defined;
- avoid implying causal identification of latent preference.

Add a diagram with three modules:

1. dynamic claim extraction;
2. temporal grounding;
3. counterfactual alignment.

Add ablation and cost in the main text, detailed prompts/errors in appendix.

### Limitations

Do not bury major reviewer concerns. State them proactively:

- observed history is not latent preference;
- benchmark focuses on long, review-rich users;
- omission/completeness are separate axes;
- CTF is an offline diagnostic, not an online evaluator;
- LLM-based evaluators are costly and can be biased.

Then explain what the paper does to mitigate each.

## 5. Exact New Tables/Figures to Add

### Main paper tables

1. **Table 1: FaithProfile-Bench data and annotation statistics**
2. **Table 2: Evaluator capabilities and cost**
3. **Table 3: Main benchmark results with macro-F1, AUROC, AUPRC, κ, CI**
4. **Table 4: CTF ablation and perturbation results**
5. **Table 5: Downstream filtering/repair experiment**

### Main paper figures

1. **Utility vs faithfulness Pareto plot** — likely already supported by `scatter_utility_vs_unfaithful.png`.
2. **Pattern/severity distribution** — stacked bar or heatmap by dataset/model.
3. **CTF score distribution** — faithful vs temporal-unfaithful profiles.
4. **Pipeline error breakdown** — extraction miss, over-grounding, alignment hallucination, thresholding.

### Appendix

- full annotation rubric;
- prompts for profile generation and judging;
- threshold sweep plots;
- additional per-domain/per-model results;
- artifact schema;
- examples for P1--P5;
- perturbation construction details.

## 6. Current Repo Assets That Can Be Used Immediately

Available data/scripts found in the workspace:

| Asset | Use |
|---|---|
| `data_curation/merged_all_pattern_judged.json` | 532 profile-level pattern labels with severity/evidence |
| `our_data/merged_all_pattern_judged_with_history.json` | same data with histories attached |
| `data_curation/temporal_unfaithful_examples.json` | 309 P4/P5 examples for temporal analysis |
| `our_data/all_rejudge_prompts.jsonl` | ready-made rejudge prompts for strong LLM validation |
| `our_data/collect_results.py` | merges external LLM responses into final JSON |
| `our_data/rejudge_claude_opus.py` | direct Claude rejudge script if API is available |
| `baselines/run_ctf_evaluation.py` | 3-step CTF pipeline |
| `baselines/1_dynamic_preference_extractor.py` | CTF step 1 |
| `baselines/2_temporal_fact_grounder.py` | CTF step 2 |
| `baselines/3_temporal_disorder_detector.py` | CTF step 3 |
| `baselines/random_baseline.py` | actually LLM classifier baseline, despite name |
| `baselines/minicheck_baseline.py` | MiniCheck baseline |
| `baselines/alignscore_baseline.py` | AlignScore baseline |
| `baselines/spirit_ppl_baseline.py` | PPL baseline |
| plotting scripts and PNGs | quick figure refresh |

Important repo caveats:

- `data_curation/5-faithfulness_pattern_judge.py` currently has `DATASETS_ROOT =` without value; fix before reuse.
- Several baseline scripts hardcode `causal_faithfulness/datasets/...`, but actual datasets are in `e:/userprofile-bench/datasets/...` or `original_history/...`.
- `our_data/rejudge_faithfulness.py` sets `LLM_BACKEND = "claude"` but dispatches non-xdata to Venus; use `rejudge_claude_opus.py` or `rejudge_faithfulness_claude_opus.py` instead.
- No `responses.jsonl`, `rejudged*.json`, baseline metric JSON, or CTF step output JSON was found yet.

## 7. Ten-Day Execution Plan

### Day 1 — Paper surgery and consistency

- Fix total benchmark count consistency: 532 vs 583.
- Rewrite abstract, introduction, contributions, task scope.
- Add “observed-evidence faithfulness, not latent preference recovery” framing.
- Draft artifact statement and data schema.
- Fix typos: `FaithfProfile`, `Implemetation`, `Unfaitfhul`, spacing issues.

Deliverables:

- revised intro/problem/dataset sections;
- artifact appendix skeleton;
- consistency checklist.

### Day 2 — Annotation transparency package

- Build annotation statistics table.
- Add per-pattern and binary agreement.
- Add counts for from-scratch / audited / excluded / ambiguous cases.
- Add annotator qualification and adjudication details.
- Add data card / artifact card.

Deliverables:

- annotation table in main;
- full protocol in appendix.

### Day 3 — Severity-aware analysis

- Aggregate pattern severity from `merged_all_pattern_judged.json`.
- Produce severity distribution by pattern/model/dataset.
- Add severity-weighted score and model ranking.
- Add 2--3 examples showing mild vs severe cases.

Deliverables:

- severity table/figure;
- binary-vs-severity paragraph.

### Day 4 — Threshold/calibration and metrics

- Add macro-F1, balanced accuracy, AUROC, AUPRC, κ.
- Run/tune thresholds for continuous baselines where possible.
- Add bootstrap CIs.
- Create threshold sweep appendix plot.

Deliverables:

- updated benchmark result table;
- threshold details paragraph.

### Day 5 — Strong LLM rejudge / baseline

- Use `all_rejudge_prompts.jsonl` to run a strong LLM judge on all or a large subset.
- Merge with `collect_results.py`.
- Report agreement with existing labels and where the strong judge disagrees.
- If API/time limited, run a stratified 150-profile subset.

Deliverables:

- strong judge baseline result;
- label reliability cross-check.

### Day 6 — CTF ablations

- Run or compute:
  - Full CTF;
  - w/o counterfactual;
  - w/o extraction;
  - w/o grounding;
  - w/o alignment.
- Add cost and runtime.
- Add error breakdown.

Deliverables:

- CTF ablation table;
- error analysis paragraph and table.

### Day 7 — Perturbation robustness

- Implement at least block reversal and recency swap on a subset.
- Report whether conclusions hold.
- If no time, add small-scale TripAdvisor-only study and clearly label it as subset analysis.

Deliverables:

- perturbation robustness table.

### Day 8 — Downstream actionability

Pick one:

- profile filtering experiment; or
- profile repair experiment.

Preferred: profile repair, because it is easy to explain and actionable.

Deliverables:

- before/after faithfulness;
- before/after recommendation utility;
- example repaired profile.

### Day 9 — Generalization / safe under-generation

- Add short-history or review-stripped stress test on a small subset.
- Add temporal-claim coverage metric.
- Add safe-under-generation discussion.

Deliverables:

- stress test table;
- temporal coverage table.

### Day 10 — Final EMNLP polish

- Compress main paper to fit long-paper limit.
- Move extra details to appendix.
- Ensure all claims are tied to tables/figures.
- Run grammar/formatting pass.
- Check reproducibility checklist.
- Prepare anonymous artifact link if required.

Deliverables:

- submission-ready PDF;
- appendix;
- artifact package.

## 8. If Time Runs Out: Minimal Winning Set

If only 10 days and compute is constrained, prioritize exactly these five additions:

1. **Annotation transparency table + artifact statement.**
2. **Severity-aware analysis using existing `severity` fields.**
3. **Threshold/calibration protocol with macro-F1/AUROC/AUPRC/CI.**
4. **CTF ablation + cost + error analysis.**
5. **One downstream repair/filtering experiment on a stratified subset.**

Do not spend time trying to grow the dataset to 1,000 unless annotation quality is real. A rushed scale-up is less valuable than a highly transparent 532-instance benchmark.

## 9. What Not to Do

- Do not claim observed histories are the ground truth of latent preference.
- Do not overclaim CTF as causal identification of user preference.
- Do not add a new taxonomy dimension without annotation quality.
- Do not present CTF cost as negligible for online use; call it an offline diagnostic / teacher model.
- Do not leave artifact release vague.
- Do not rely only on accuracy under severe label imbalance.
- Do not leave baseline thresholds at undocumented defaults.
- Do not bury reviewer concerns in limitations only; address them in main text.

## 10. Bottom-Line Strategy

The path to EMNLP main is not “add more experiments randomly.” It is:

1. **Make the benchmark look trustworthy and reusable.**
2. **Turn binary-label coarseness into a hierarchical/severity-label strength.**
3. **Show generic faithfulness metrics fail for principled reasons.**
4. **Validate CTF as specifically temporal, not just a bigger LLM pipeline.**
5. **Show at least one practical use: profile repair/filtering improves reliability.**

If these five things are in the revision, the paper’s story becomes main-track credible: a new benchmark with transparent annotation, structured labels, rigorous evaluation, a validated temporal diagnostic method, and practical implications for LLM-based recommender systems.
