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

## Models

The following profiling models were used to generate the released NL user profiles. Access dates should be filled from the corresponding API logs or model-download records.

| Provider | Model identifier | Access date |
|---|---|---|
| OpenAI | `gpt-4o` | `[2026-05-05]` |
| OpenAI | `gpt-4.1` | `[2026-05-05]` |
| Moonshot AI | `Kimi-K2-Instruct-0905` | `[2026-05-05]` |
| Tencent HY | `HY-3-Preview` | `[2026-05-25]` |
| Anthropic | `Claude-Sonnet-4.5` | `[2026-05-05]` |
| DeepSeek | `DeepSeek-V4-Flash` | `[2026-05-25]` |
| Google | `Gemini-3-Flash` | `[2026-05-05]` |

| Deployment | Provider | Model identifier | Access date |
|---|---|---|---|
| Local inference | Alibaba Cloud Qwen | `Qwen3-8B` | `[2026-05-05]` |
| Local inference | Google | `Gemma-3-27B-Instruct` | `[2026-05-05]` |
| Local inference | Mistral AI | `Mistral-7B-Instruct-v0.3` | `[2026-05-01]` |

For each model, the repository also records the prompt template, temperature, maximum output length, and random seed where supported. Exact regeneration of proprietary-model outputs may not be possible after provider-side model updates or model retirement.

## Intended Use
Evaluation of faithfulness in NL user profiles for recommendation.

## Limitations
The benchmark focuses on long-history, review-grounded users and does not cover
cold-start, implicit-feedback-only, or non-review settings.

## License
Third-party source data are excluded from this license.
