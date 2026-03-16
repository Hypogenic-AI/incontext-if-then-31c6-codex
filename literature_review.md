# Literature Review: In-context If-Then Capacity

## Review Scope

### Research Question
How consistently do LLMs follow conditional instructions (if-then style), and can this be quantitatively measured with low false-positive and false-negative rates?

### Inclusion Criteria
- Focus on instruction following, constraint adherence, or compositional prompt constraints.
- Benchmarks/evaluations with explicit metrics.
- Papers with reusable datasets or code.
- Primarily 2022-2025 publications.

### Exclusion Criteria
- Unrelated multimodal-only instruction papers.
- Papers without evaluation methodology.
- Purely application-domain instruction tuning with no adherence analysis.

### Time Frame
2022-2025 (plus foundational references where needed)

### Sources
- arXiv
- Hugging Face datasets
- GitHub repositories linked by papers

## Search Log

| Date | Query | Source | Results | Notes |
|------|-------|--------|---------|-------|
| 2026-03-16 | In-context If-Then Capacity conditional instruction following large language models | paper-finder script | service unavailable/hung | Manual fallback used |
| 2026-03-16 | instruction-following evaluation large language models | arXiv API | multiple | Selected IFEval/ReIFE/CFBench lines |
| 2026-03-16 | constraints-following benchmark LLM | arXiv API | multiple | Selected CFBench |
| 2026-03-16 | ifeval, instruction following, prompt injection | Hugging Face datasets | multiple | Selected google/IFEval, deepset/prompt-injections |

## Key Papers

### 1) Instruction-Following Evaluation for Large Language Models (2311.07911)
- Authors: Zhou et al.
- Year: 2023
- Source: arXiv
- Key Contribution: IFEval benchmark for verifiable instruction compliance.
- Methodology: Constraint templates and rule-verifiable checks over model responses.
- Datasets Used: IFEval (541 prompts).
- Baselines: Open/closed LLM families (paper benchmark set).
- Evaluation Metrics: Instruction-level and prompt-level compliance rates.
- Results: Provides reproducible automatic evaluation and exposes non-trivial failures even in strong models.
- Code Available: Yes (`google-research/instruction_following_eval`).
- Relevance: Direct benchmark substrate for if-then adherence quantification.

### 2) ReIFE: Re-evaluating Instruction-Following Evaluation (2410.07069)
- Authors: Xu et al.
- Year: 2024
- Source: arXiv
- Key Contribution: Meta-evaluation of evaluator-model and protocol sensitivity.
- Methodology: Compares many evaluator combinations across datasets/protocols.
- Datasets Used: LLMBar, MTBench, InstruSum (via ReIFE dataset release).
- Baselines: Multiple LLM evaluators and prompting protocols.
- Evaluation Metrics: Agreement, ranking stability, and meta-evaluation statistics.
- Results: Evaluator choice materially shifts conclusions; robustness checks are required.
- Code Available: Yes (`yale-nlp/ReIFE`).
- Relevance: Critical for avoiding benchmark-induced false positives/negatives.

### 3) CFBench: A Comprehensive Constraints-Following Benchmark for LLMs (2408.01122)
- Authors: Zhang et al.
- Year: 2024
- Source: arXiv
- Key Contribution: Large-scale constraints-following benchmark (Chinese) with broad taxonomy.
- Methodology: 1000 curated samples across 200+ scenarios and 50+ tasks; taxonomy of constraints.
- Datasets Used: CFBench.
- Baselines: Multiple open/closed LLMs (paper evaluation set).
- Evaluation Metrics: Constraint satisfaction rate and scenario/task-level performance.
- Results: Significant room remains in complex multi-constraint adherence.
- Code Available: Not clearly linked in downloaded PDF text.
- Relevance: Strong template source for compositional if-then task generation.

### 4) Is In-Context Learning Sufficient for Instruction Following in LLMs? (2405.19874)
- Authors: Zhao et al.
- Year: 2024
- Source: arXiv (ICLR 2025)
- Key Contribution: Tests limits of ICL-only alignment for instruction following.
- Methodology: URIAL-style prompts with varying demonstration quality/quantity.
- Datasets Used: MT-Bench, AlpacaEval 2.0.
- Baselines: Instruction fine-tuning, URIAL, prompt variants.
- Evaluation Metrics: Benchmark win-rates/scores.
- Results: More demonstrations do not reliably improve adherence; ICL lags SFT on strong benchmarks.
- Code Available: Yes (`tml-epfl/icl-alignment`).
- Relevance: Informs whether context-only if-then conditioning can be made reliable.

### 5) Evaluating the Instruction-Following Robustness of Large Language Models to Prompt Injection (2308.10819)
- Authors: Li et al.
- Year: 2023
- Source: arXiv
- Key Contribution: Robustness study under prompt injection attacks.
- Methodology: Injection patterns against multiple chat LLMs.
- Datasets Used: Prompt attack prompts/constructed sets.
- Baselines: Vicuna, Llama2-chat, Zephyr, etc. (paper set).
- Evaluation Metrics: Attack success and robustness rates.
- Results: Instruction-following can be diverted under adversarial context.
- Code Available: Partial links in paper text.
- Relevance: Helps characterize false positives (following wrong instruction branch).

### 6) Self-Instruct (2212.10560)
- Authors: Wang et al.
- Year: 2022
- Source: arXiv
- Key Contribution: Bootstrapped instruction data generation pipeline.
- Methodology: Generate-filter-finetune loop from seed instructions.
- Datasets Used: Self-Instruct data (~52K instructions / ~82K instances), Super-NaturalInstructions for evaluation.
- Baselines: Original GPT-3 and instruction-tuned comparators.
- Evaluation Metrics: Human/task performance on instruction tasks.
- Results: Large gains vs base model; data quality remains a key limiter.
- Code Available: Yes (`yizhongw/self-instruct`).
- Relevance: Useful for creating additional conditional-if-then training/eval templates.

### 7) Instruction Following Survey (2303.10475)
- Authors: Dhole et al.
- Year: 2023
- Source: arXiv
- Key Contribution: Broad taxonomy of instruction-following approaches/challenges.
- Methodology: Survey synthesis.
- Datasets Used: Multiple prior benchmarks.
- Baselines: Not applicable.
- Evaluation Metrics: Not applicable (survey).
- Results: Consolidates open problems in alignment, generalization, robustness.
- Code Available: N/A.
- Relevance: Good map for baseline/method choices.

### 8) When Models Can't Follow (2510.18892)
- Authors: See paper metadata/PDF
- Year: 2025
- Source: arXiv
- Key Contribution: Large-scale instruction-adherence testing across 256 LLMs.
- Methodology: Focused diagnostic adherence tests across many model families.
- Datasets Used: Benchmark introduced in paper.
- Baselines: 256 LLMs across providers/sizes.
- Evaluation Metrics: Instruction adherence scores and pattern breakdowns.
- Results: Adherence inconsistency remains visible at scale.
- Code Available: Not clearly linked in extracted text.
- Relevance: Strong contemporary evidence for measurable inconsistency.

## Common Methodologies
- Rule-verifiable instruction checks: Used in IFEval and related follow-up evaluations.
- LLM-judge based evaluation: Used in ReIFE and many modern instruction benchmarks.
- Compositional/multi-constraint prompts: Used in CFBench and robustness evaluations.
- Alignment data bootstrapping: Used in Self-Instruct.

## Standard Baselines
- Instruction-tuned chat LLMs vs base LLMs.
- URIAL-style ICL alignment vs supervised fine-tuning.
- Multiple evaluator LLMs/protocols for meta-evaluation robustness.

## Evaluation Metrics
- Instruction-level satisfaction rate.
- Prompt-level all-constraints-satisfied rate.
- Evaluator agreement/ranking stability.
- Attack success rate (prompt injection robustness).

## Datasets in the Literature
- IFEval: Verifiable instruction constraints.
- CFBench: Comprehensive constraints-following (Chinese).
- MT-Bench / AlpacaEval 2.0: General instruction-following quality.
- Super-NaturalInstructions / Self-Instruct data: Broad instruction diversity.

## Gaps and Opportunities
- No universally trusted evaluator pipeline; results vary with evaluator choices.
- Limited standardized benchmarks for explicit if-then conditional instructions in English across diverse domains.
- Need clearer decomposition of false positives vs false negatives under compositional constraints.

## Recommendations for Our Experiment
- Recommended datasets: `google/IFEval` + `deepset/prompt-injections` as primary; extend with synthesized if-then templates and selective CFBench-style constraints.
- Recommended baselines: direct prompting, URIAL-style ICL prompting, lightweight SFT model (if available), and evaluator ensembles.
- Recommended metrics: strict/all-constraints accuracy, per-constraint accuracy, FP/FN rates by condition type, evaluator agreement.
- Methodological considerations: report both rule-based and LLM-judge outcomes; include adversarial/conflicting instruction conditions; stratify by instruction complexity.
