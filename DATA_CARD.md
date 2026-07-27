# FaithProfile-Bench Data Card

## Contents
- Generated natural-language profiles
- Claim-level evidence links
- Binary and graded faithfulness labels
- P1--P5 pattern labels
- Profiling-model identifiers and generation metadata

## Source Data
The benchmark is derived from TripAdvisor, Yelp2019, and Amazon Movies & TV.
Original reviews, ratings, and item metadata remain governed by their original
licenses and terms. They are not redistributed unless explicitly permitted.

## Reconstruction
1. Obtain each source dataset from its official provider.
2. Run the released preprocessing scripts.
3. Reconstruct the selected user histories using the released anonymized IDs,
   split files, and random seeds.
4. Use the released prompts and generation configurations to regenerate profiles.
5. Join regenerated histories with the released annotations.

## Models
The repository records provider, model identifier, access date, prompt,
temperature, maximum output length, and seed where supported. Proprietary API
outputs may not be exactly reproducible after provider-side model updates.

## Intended Use
Evaluation of faithfulness in NL user profiles for recommendation.

## Limitations
The benchmark focuses on long-history, review-grounded users and does not cover
cold-start, implicit-feedback-only, or non-review settings.

## License
Third-party source data are excluded from this license.
