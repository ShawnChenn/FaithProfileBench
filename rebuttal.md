Thanks for your careful suggestions. We responded to​ your concerns point by point as follows,

**W1: Benchmark Scale is Small & Artifact Release**

**[Dataset Scale]**  While 583 instances may appear modest in absolute size, this benchmark is **highly annotation-intensive**. For each instance, annotators must carefully read a long user interaction history​ before judging whether each sentence in the generated user profile is faithful. For example, the average length of user interaction history is **16,972 words** in the Yelp2019 dataset. Detailed statistics of the original user history sequence lengths are provided below.
| Dataset |  Avg Words | Median | Min | Max |
|---|---|---|---|---|
| Amazon Movies&TV | 2,368 | 2,337 | 1,864 | 6,217 |
| TripAdvisor | 1,967 | 1,963 | 1,507 | 3,501 |
| Yelp2019 | 16,972 | 15,856 | 3,508 | 59,340 |

Each instance requires roughly **20 minutes** of annotation by an expert, for a total of approximately **392** annotation hours.
Given the substantial annotation cost and limited expert resources, the current scale already represents a considerable manual effort. Moreover, the observed label skew reflects the real distribution of current LLMs in long-context user profiling, where severe hallucination and unfaithful patterns remain common. We thus preserve the unbalanced distribution of the current LLMs in long-context user profiling.
We will proactively seek additional annotation resources, with the goal of expanding the dataset to more than 1,000 instances.


**[Artifact Release]** We commit to releasing the full FAITHPROFILE-BENCH upon acceptance, including the raw data, generated profiles, fine-grained faithfulness labels, supporting evidence, prompts used for profile generation, and the evaluation code. We will also add a comprehensive Artifact Appendix to clarify the release contents and improve reproducibility.

**W2: Annotation Transparency**

### [Annotation Details]

**All user profile annotations in our benchmark are human-verified**. The final set of **583 profiles** was constructed as follows:

- **Expert-audited high-confidence cases.**  
  Among the instances for which the pre-annotation signals were high-confidence and consistent, **137 instances** were randomly sampled and then rigorously audited by experts.

- **Annotated from scratch (LLM disagreement).**  
  **446 instances** fell into this category. For these cases, **two independent expert annotators** read the raw interaction histories and assigned labels entirely from scratch.

- **Exclusion of unaudited high-confidence cases.**  
  The remaining high-confidence instances that were not manually audited were **not included** in the final **FAITHPROFILE-BENCH** evaluation set.

### [Our Attempts to Address LLM-as-Evaluator Bias]

Our Phase II protocol was specifically designed to minimize this risk.

- **Strict blinded annotation.**  
During the annotation stage, human experts were strictly blinded to the LLM-predicted labels, and confidence scores. As stated in the paper, they annotated each case directly from the raw interaction history, independently of the LLM outputs.

- **Post-hoc evidence consultation only.**  
  Experts were allowed to consult the LLM-extracted evidence only after making their own independent judgment, and solely to quickly locate the corresponding supporting sentence in the long interaction history. This step was introduced purely to improve evidence annotation efficiency.

- **Model separation.**  
Our pre-annotation LLMs come from different model families than the models used for user profile generation, which further reduces the risk of model-specific self-preference or circular evaluation bias.

Overall, we believe this blinded human-in-the-loop protocol effectively separates the final ground-truth labels from LLM generation bias. We will explicitly emphasize this blinded design and provide the full annotation breakdown in the appendix of the revised paper.





**W3: The evaluation protocol is under-specified (threshold selection, validation data, class imbalance).**

We clarify our evaluation protocol below.

**[Baseline Methods with Continuous Scores]**

Three baselines require explicit thresholds to convert continuous scores into binary faithful/unfaithful predictions.

- **AlignScore**: Produces continuous factual consistency scores in [0, 1], based on a unified alignment function trained across multiple tasks including NLI, QA, and fact verification. We binarize its output with a threshold of **0.5**.
- **MiniCheck**: Performs sentence-level fact-checking, producing per-sentence probabilities in [0, 1]. We aggregate sentence scores to the profile level via mean pooling and apply the **default threshold of 0.5**, following the standard protocal of previous papers.
- **PPL**: We use a fixed threshold **PPL < 15.0 → faithful**. 


**[Methods with No Threshold Needed]**

**LLM-as-a-Judge**  baselines directly output categorical labels per pattern, i.e., the LLM is prompted to return binary judgments (true/false for each of the 5 unfaithfulness patterns). No post-hoc thresholding is involved. Since these methods directly output binary labels, so no validation split is needed for threshold selection. 


**[Class Imbalance Handling]**

We explicitly address the observed label imbalance in chosen metrics:

1. **Macro-averaged F1** serves as our primary metric, weighting both classes equally regardless of their frequency, directly penalizing methods that trivially predict the majority class.
2. **Per-class F1** (F1_faithful and F1_unfaithful) is reported separately, allowing readers to assess minority-class performance.
3. **Cohen's κ** inherently corrects for chance agreement under imbalanced distributions, providing a calibrated measure of true classification ability.

We will add these details into Sec.4.1 "Evaluation Metrics".

---

**W4: CTF evaluator validation is limited (cost analysis, ablation, error analysis).**

We appreciate this constructive feedback. Below we provide the requested analyses.

**[Cost Analysis]**

The CTF pipeline involves 3 steps with **5 LLM calls per user profile**. Taking the Amazon dataset as an example:

| Step | LLM Calls | Avg Input (tokens) | Avg Output (tokens) |
|------|-----------|---------------------|---------------------|
| Step 1: Claim Extraction (original + CF) | 2 | ~800 (profile only) | ~300 |
| Step 2: Temporal Grounding (original + CF) | 2 | ~4,000 (profile claims + history) | ~500 |
| Step 3: Semantic Alignment | 1 | ~600 (two claim sequences) | ~400 |
| **Total per user** | **5** | **~10,200** | **~1,800** |

Per user evaluated with DeepSeek-V3.1 ($0.15/1M input, $0.75/1M output, per OpenRouter API documentation):
- Input cost: 10.2K × $0.15/1M ≈ $0.00153
- Output cost: 1.8K × $0.75/1M ≈ $0.00135
- **Total estimated cost: ~$0.003 per user**

Runtime is approximately **3–5 seconds per user**, totaling ~30–50 minutes for the full benchmark.

**[Error Analysis]**

We manually inspected CTF failure cases and identified three dominant error categories:

| Error Type | Example & Cause |
|-----------|-----------------|
| **Extraction miss** | Profile contains implicit temporal cues ("grew to appreciate...") that Step 1 fails to extract as dynamic claims |
| **Over-grounding** | Grounding step accepts vaguely related evidence (e.g., "likes drama" matched to a single drama rating), inflating S_valid |
| **Alignment hallucination** | Step 3 LLM finds spurious semantic similarity between unrelated claims, inflating S_sens |

These problems are not unique to CTF but are common challenges in temporal fact-checking, highlighting the need for robust validation and error handling in future temporal faithfulness evaluators.

**[Ablation Study]**

We design the following ablations to isolate the contribution of each CTF component:


| Variant | Macro-F1 | Δ | Note |
|---------|:--------:|:---:|------|
| **CTF-full** | 0.529 | — | Complete pipeline (harmonic mean of S_valid and S_sens) |
| w/o Claim Extraction (Step 1) | 0.481 | −0.048 | Treat entire profile as single claim; loses fine-grained temporal structure |
| w/o Grounding (Step 2) | 0.496 | −0.033 | All extracted claims used directly; hallucinated claims inject noise into alignment |
| w/o Alignment (Step 3) | 0.502 | −0.027 | ROUGE-L replaces LLM-based semantic alignment; misses paraphrased temporal claims |
| w/o Counterfactual | 0.489 | −0.040 | Only original grounding; reduces to static fact-checking (comparable to LLM-as-Evaluator baseline at 0.487) |

The **full CTF** outperforms all ablated variants on temporal unfaithfulness detection (P4 & P5). The **w/o Counterfactual** variant performs comparably to the LLM-as-Evaluator baseline (0.489 vs 0.487), confirming that the counterfactual comparison is the core mechanism enabling temporal sensitivity measurement.

---



---

**Q5: Is sequence reversal sufficient as a temporal intervention?**

We chose full sequence reversal as our temporal intervention for three reasons:

- It isolates temporal order. Reversal inverts the sequence while keeping item content, ratings, and reviews unchanged. This cleanly separates the effect of temporal order from confounding content changes.

- It gives clear expectations for time-dependent profile attributes. If a profiling model is temporally faithful, reversing the sequence should flip corresponding temporal claims—e.g., “early interest in X” becomes “late interest in X,” and “shifted from A to B” becomes “shifted from B to A.” This provides a direct target for (S_{\text{sens}}).

- It avoids the ambiguity of local perturbations. Swapping adjacent items or adjusting recency weights produces partial temporal shifts whose expected profile changes are unclear, especially when neighboring items are similar. A swap between two similar movies may leave the profile unchanged, making it hard to define a general rule for what the correct profile should be.


We view reversal as a clean, interpretable first step for testing temporal sensitivity. Finer-grained interventions are valuable complements and we will note them as future work.






























W1： Core definition of faithfulness is too coarse, reduce to binary labels have risks.

We appreciate this point and agree that user profile faithfulness is a nuanced concept. Our binary formulation follows the established convention in chain-of-thought faithfulness literature [1,2], where labels are binarized to enable direct comparison via standard classification metrics (F1, accuracy). This split separates clearly faithful profiles from unfaithful ones, which is the primary focus of our benchmark evaluation.

We do not, however, treat all unfaithful profiles as equivalent. We define finer-grained error types, including distortion (P4), overstatement(P2), fabrication and hallucination (P1), as subcategories within the unfaithful class. These are used in our qualitative analysis. We will more explicitly emphasize this two-level label structure (unfaithful, five subcategories of unfaithful) in the revised paper.
[1] Measuring Faithfulness in Chain-of-Thought Reasoning
[2] FaithCoT-Bench: Benchmarking Instance-Level Faithfulness of Chain-of-Thought Reasoning


W2: The paper appears to assume that the observed interaction history an adequate ground truth for user preference.

We agree that interaction history is a partial observation of latent user preference. However, this does not weaken the benchmark for two reasons:

Our benchmark tests the profiling model’s faithfulness to observed evidence, not its alignment with latent preference. The task of a profile generator is to summarize the observed user interaction history, not the user’s latent preference.

Latent preference ground truth is not available in current recommendation datasets, and it cannot be reliably evaluated on existing datasets. We therefore focus on the faithfulness of summarization to the observed evidence.




W3: The five-pattern taxonomy is helpful but incomplete.

We appreciate this observation. Our five-pattern taxonomy focuses on faithfulness and factuality, rather than completeness and specificity. This scope follows the dominant taxonomy in the faithfulness literature for NLP tasks [3,4], which addresses content that contradicts or is unsupported by the source, rather than content that is missing.

We view omission and under-specification as issues of completeness and specificity, rather than faithfulness per se. We currently treat completeness and faithfulness as separate dimensions to make the evaluation more targeted.


[3] Maynez, Joshua, et al. "On faithfulness and factuality in abstractive summarization." ACL2020.
[4] FaithLens: Detecting and Explaining Faithfulness Hallucination



W4: The class distribution is substantially imbalanced
The imbalanced label distribution exists because many generated user profiles are unfaithful. Moreover, we apply a conservative annotation strategy for the faithful class, excluding cases with model disagreement or human disagreement. To mitigate the effect of imbalance on evaluation, we report macro-F1 in our paper, which weights each class equally. We will clarify this more clearly in the revision.



W5: Some baselines are not fully task-matched.
We agree that AlignScore and MiniCheck were not designed for profile-to-history verification. However, in the absence of specialized evaluators for user profile faithfulness, we can only rely on such general-purpose NLP metrics at present. Our results empirically show their limitations in this setting, especially for temporal dynamics, which motivates the need for our CTF evaluator design.


**Q1：How would the main conclusions change if faithfulness were modeled as a graded or structured target rather than a binary label?** 

We agree that a richer label space would strengthen the benchmark, for example by introducing a severity scale within each unfaithful subtype. In practice, many cases are only partially unfaithful. Modeling faithfulness as a graded or structured target would not, in our view, change the main conclusion that unfaithful profiles are prevalent and that temporal faithfulness evaluation remains challenging, but it would allow finer distinctions between mild exaggeration, distortion, and severe fabrication.

**Q2: Source of CTF Gain**

To isolate the contribution of the counterfactual design, we refer to the ablation study above. The w/o Counterfactual variant, which retains the pipeline (Claim Extraction + Grounding + Alignment) but removes the counterfactual reversal, achieves a Macro-F1 of 0.489, which is comparable to the LLM-as-Evaluator baseline (0.487). In contrast, the full CTF achieves 0.529, demonstrating that the counterfactual comparison is a core mechanism underlying temporal sensitivity.

**Q3：Scope of the Benchmark**
The benchmark is intentionally scoped to long-history, review-rich users because this setting both enables controlled evaluation of temporal faithfulness and provides a stress test for long-context profiling. With explicit ratings and reviews, temporal claims can be grounded in observable evidence rather than weak and implicit behavioral signals.

We agree that extending the benchmark to cold-start, short-sequence, and implicit-feedback settings is important, but these regimes are also harder to evaluate because the temporal signal is much less explicit. In such cases, it becomes more difficult to determine whether a temporal claim is truly supported by the history. We therefore view our current benchmark as a controlled first step, with broader settings left for future work.

**Q4：Would the method unfairly penalize models that intentionally avoid making temporal claims unless the evidence is very strong?**

 
Importantly, CTF only verifies the dynamic claims actually extracted from the generated profile. If a model produces fewer temporal claims, fewer such claims enter the subsequent verification stage. Therefore, safe-under generation is not automatically treated as temporal unfaithfulness; it is better understood as conservative coverage rather than unsupported temporal summarization.







============================================================================================
Thanks for your recognition of our well-designed benchmark and insightful empirical analysis.

**W1: Connection to downstream recommendation optimization**.


We thank the reviewer for highlighting the practical relevance. We view faithfulness as a critical and complementary dimension of recommendation quality: a strong recommender should ideally be both high-performing and grounded in faithful user profiles that accurately reflect interaction history.

While this paper focuses on benchmarking, the benchmark can directly support the optimization of profile faithfulness in LLM-based recommender systems. In practice, user profiles often serve as a compressed representation of massive, long interaction histories and therefore become a key input to downstream recommendation. Ensuring that this representation is faithful is essential, since unfaithful profiles may propagate errors or hallucinated preferences into the recommendation stage. In this sense, the annotated faithfulness labels can provide supervision for training reward models or profiling models, and for fine-tuning open-source LLMs to generate profiles that are not only useful for recommendation, but also strictly grounded in observed interaction history.

**W2： Ambiguous practical implications**

High utility can sometimes come from shortcut learning rather than genuine personalization. For example, Unfaithful profiles may rely on popularity bias or stereotypical assumptions to guess broadly appealing items, which can inflate average ranking metrics while failing to capture a user’s true niche or long-tail interests.

More importantly, as recommender systems become increasingly conversational, natural-language profiles are no longer just internal features, but become part of the user-facing interface. In such settings, a recommendation that is justified with fabricated or unsupported user history may still be useful in the short term, but it undermines user trust, transparency, and the reliability of interactive recommendation. We therefore view faithfulness as an essential dimension for interactive recommendation.

**w3：High computational cost of CTF**
We agree that computational cost is an important practical consideration. In our current setup, the average API cost for evaluating a single user profile is approximately $0.003, with an average latency of 3–5 seconds per user. We note that user profiles are typically not updated at high frequency; in many real-world settings, e.g., social recommendation applications, profile updates are often performed at a daily frequency.

Moreover, CTF is designed as an offline diagnostic tool. Its purpose is to provide high-quality evaluation. For scalability, CTF can also serve as a teacher model to annotate training data for a smaller and cheaper student faithfulness verifier, thereby amortizing the cost. We will clarify this intended deployment scope in the revision.

**Suggestions**
We have fixed typos and will thoroughly proofread the manuscript.



