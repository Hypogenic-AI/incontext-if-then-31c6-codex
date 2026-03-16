# Resources Catalog

## Summary
This document catalogs papers, datasets, and code repositories gathered for research on in-context if-then capacity in LLMs.

## Papers
Total papers downloaded: 8

| Title | Authors | Year | File | Key Info |
|------|---------|------|------|----------|
| Instruction-Following Evaluation for LLMs | Zhou et al. | 2023 | papers/2311.07911_instruction_following_evaluation_llms.pdf | Official IFEval benchmark |
| ReIFE | Xu et al. | 2024 | papers/2410.07069_reife_reevaluating_instruction_following_evaluation.pdf | Evaluator/protocol meta-eval |
| CFBench | Zhang et al. | 2024 | papers/2408.01122_cfbench_constraints_following_benchmark.pdf | Comprehensive constraint benchmark |
| Is ICL Sufficient for Instruction Following? | Zhao et al. | 2024 | papers/2405.19874_in_context_learning_sufficient_instruction_following.pdf | ICL vs SFT for alignment |
| Robustness to Prompt Injection | Li et al. | 2023 | papers/2308.10819_instruction_following_robustness_prompt_injection.pdf | Conflicting instruction robustness |
| Self-Instruct | Wang et al. | 2022 | papers/2212.10560_self_instruct_aligning_llms.pdf | Synthetic instruction data pipeline |
| Instruction Following Survey | Dhole et al. | 2023 | papers/2303.10475_instruction_following_survey.pdf | Method/benchmark landscape |
| When Models Can't Follow | see PDF | 2025 | papers/2510.18892_when_models_cant_follow_instruction_adherence.pdf | 256-model adherence study |

See `papers/README.md` for details.

## Datasets
Total datasets downloaded: 2

| Name | Source | Size | Task | Location | Notes |
|------|--------|------|------|----------|-------|
| IFEval | HuggingFace `google/IFEval` | 541 | Verifiable instruction following | datasets/google_ifeval/ | Primary benchmark |
| Prompt Injections | HuggingFace `deepset/prompt-injections` | 662 | Robustness to instruction conflicts | datasets/deepset_prompt_injections/ | Adversarial evaluation |

See `datasets/README.md` for download and loading instructions.

## Code Repositories
Total repositories cloned: 5

| Name | URL | Purpose | Location | Notes |
|------|-----|---------|----------|-------|
| ReIFE | https://github.com/yale-nlp/ReIFE | Evaluator meta-evaluation | code/reife/ | Includes configs, run scripts |
| ICL Alignment | https://github.com/tml-epfl/icl-alignment | ICL alignment experiments | code/icl-alignment/ | URIAL-based scripts |
| Self-Instruct | https://github.com/yizhongw/self-instruct | Synthetic instruction data generation | code/self-instruct/ | End-to-end scripts |
| AlpacaEval | https://github.com/tatsu-lab/alpaca_eval | Evaluation CLI/benchmark | code/alpaca-eval/ | Widely used comparison harness |
| Google Research IFEval | https://github.com/google-research/google-research | Official IFEval code | code/google-research/instruction_following_eval/ | Sparse checkout |

See `code/README.md` for key files and notes.

## Resource Gathering Notes

### Search Strategy
- Attempted paper-finder script first (service appeared unavailable/hung).
- Used manual arXiv discovery + Hugging Face dataset search + paper-linked GitHub extraction.
- Prioritized papers with explicit benchmarks/evaluation code for instruction adherence.

### Selection Criteria
- Direct relevance to conditional/constraint instruction following.
- Availability of reproducible datasets and code.
- Inclusion of robustness and evaluator-stability analysis.

### Challenges Encountered
- arXiv and Semantic Scholar API rate-limiting during metadata enrichment.
- Paper-finder service non-responsive in this environment.
- Full Natural Instructions download too large for this phase; kept as recommended optional resource.

### Gaps and Workarounds
- Some newer papers lacked easily extractable code links from PDF text.
- Worked around by prioritizing repositories with clear public implementations.

## Recommendations for Experiment Design

1. Primary dataset(s): Start with `google/IFEval`; augment with `deepset/prompt-injections` for conflict conditions.
2. Baseline methods: direct prompting, URIAL-style ICL prompts, and at least one instruction-tuned baseline model.
3. Evaluation metrics: strict prompt-level pass, per-constraint pass, FP/FN rates, and evaluator agreement.
4. Code to adapt/reuse: `instruction_following_eval` for rule checks, `ReIFE` for evaluator robustness, `alpaca_eval` for standardized comparative scoring.

## Research Execution Log (2026-03-16)

- Built and executed a controlled conditional-if-then benchmark using local IFEval topics and prompt-injection conflict-style suffixes.
- Implemented experiment harness: `src/run_experiment.py` (real API calls, retries, caching, deterministic scoring).
- Implemented analysis pipeline: `src/analyze_results.py` (bootstrap CIs, Friedman tests, Wilcoxon with Holm correction, effect sizes, plots).
- Generated outputs in `results/`:
  - `scored_outputs.csv` (768 generations)
  - `summary_metrics.csv`, `overall_metrics_with_ci.csv`
  - `friedman_tests.csv`, `pairwise_wilcoxon.csv`
  - plots under `results/plots/`
- Main outcome: conditional capacity is measurable and instruction-family-dependent, with strongest failures on exact-count constraints.
