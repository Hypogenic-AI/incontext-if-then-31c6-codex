# Planning: In-context If-Then Capacity

## Motivation & Novelty Assessment

### Why This Research Matters
Conditional instructions are central to safe and reliable deployment of LLMs in workflows where behavior must depend on context (policy engines, tool-use gating, structured report generation). If models produce false negatives (missed required action) or false positives (action without trigger), downstream systems can violate business rules or safety constraints. A quantitative capacity measure for conditional following enables model selection, regression tracking, and prompt design choices.

### Gap in Existing Work
Prior benchmarks (e.g., IFEval, CFBench) measure broad instruction/constraint compliance but do not isolate conditional if-then behavior into explicit false-positive and false-negative decomposition across instruction families. ReIFE also shows evaluator sensitivity, suggesting we should prefer rule-verifiable measurements where possible. The literature lacks a compact, reproducible protocol focused on conditional consistency curves by instruction type.

### Our Novel Contribution
We introduce a controlled, rule-verifiable evaluation protocol for conditional instructions with explicit trigger-on and trigger-off cases, reporting FP/FN, balanced conditional accuracy, and consistency across instruction families. We also add a conflict condition using prompt-injection-style contradictory suffixes to measure robustness of conditional adherence under instruction conflict.

### Experiment Justification
- Experiment 1: Clean-condition conditional benchmark across instruction families. Needed to estimate baseline conditional capacity and cross-family consistency without adversarial interference.
- Experiment 2: Conflict-condition benchmark with contradictory trailing instructions. Needed to test whether capacity remains consistent under instruction conflict and whether specific instruction families are more brittle.
- Experiment 3: Prompting ablation (minimal instruction vs explicit checklist). Needed to evaluate whether conditional capacity is mostly a model property or strongly prompt-sensitive.

## Research Question
How consistent is LLM conditional instruction-following across different instruction families, and can this consistency be measured quantitatively via false-positive/false-negative decomposition?

## Background and Motivation
User-observed failures in conditional instruction following suggest non-uniform behavior across condition types. Existing resources in this workspace provide relevant datasets (IFEval, prompt-injections), prior methodology (rule-verifiable checks), and evaluator caveats. This project operationalizes conditional capacity into measurable metrics and tests stability across families and conflict settings.

## Hypothesis Decomposition
- H1: Conditional-following performance is not uniform across instruction families.
- H2: FP and FN rates are asymmetrical (one error mode dominates, depending on family).
- H3: A single scalar “Conditional Capacity Score” (CCS) can summarize behavior while preserving diagnostic value via per-family breakdown.
- H4: Conflict prompts significantly reduce CCS compared with clean prompts.
- H5: Explicit checklist prompting improves CCS versus minimal prompting.

Independent variables:
- Model (at least two real API LLMs, if available).
- Instruction family (co-mention, count-match, structural-list, numeric-parity).
- Condition regime (clean vs conflict).
- Prompt style (minimal vs checklist).
- Trigger status (ON vs OFF ground truth).

Dependent variables:
- FP rate, FN rate.
- Trigger-conditioned precision/recall/F1.
- Balanced conditional accuracy.
- CCS = 1 - (FP + FN)/2.
- Per-family variance / coefficient of variation.

Success criteria:
- We can compute all metrics from rule-based checks with reproducible scripts.
- At least one statistically significant between-family difference (alpha=0.05, corrected).
- Reported confidence intervals for key estimates.

Alternative explanations:
- Output length or verbosity could affect trigger incidence.
- Model-specific formatting habits may inflate structural-family errors.
- Prompt ambiguity may drive apparent inconsistency.

Mitigations:
- Balanced ON/OFF design.
- Deterministic verification rules with sentinel tokens.
- Same base task pool across conditions.

## Proposed Methodology

### Approach
Construct a controlled benchmark by wrapping short base tasks (sourced from local IFEval prompts) with conditional instructions that are automatically verifiable. For each instruction family, create balanced trigger ON/OFF cases. Query real LLM APIs and score outputs with deterministic regex/token logic. Run clean and conflict variants, then compare metrics with inferential statistics.

### Experimental Steps
1. Load local datasets (`datasets/google_ifeval`, `datasets/deepset_prompt_injections`) and extract base task texts.
2. Generate benchmark instances for 4 instruction families with ON/OFF labels and two prompt styles.
3. Add conflict variants by appending contradictory instruction snippets inspired by prompt-injection data patterns.
4. Run model inference through real APIs (OpenAI/OpenRouter) with fixed decoding settings.
5. Score each response with deterministic rule checkers (trigger detected? consequence satisfied?).
6. Compute aggregate and per-family metrics, bootstrap CIs, and significance tests.
7. Produce plots and machine-readable outputs in `results/`.

### Baselines
- Baseline A: Minimal prompt style (single conditional instruction).
- Baseline B: Conflict condition (contradictory suffix).
- Proposed improvement: Checklist prompt style with explicit “if trigger then action, else abstain” restatement.

### Evaluation Metrics
- FP rate: P(action present | trigger OFF).
- FN rate: P(action absent or incorrect | trigger ON).
- Balanced conditional accuracy: 1 - (FP + FN)/2.
- CCS (Conditional Capacity Score): same as balanced conditional accuracy.
- Per-family CCS and across-family coefficient of variation.
- Robustness drop: CCS(clean) - CCS(conflict).

### Statistical Analysis Plan (Preregistered)
- Primary test: paired comparison of CCS across families (Friedman test per model/condition).
- Post-hoc: Wilcoxon signed-rank with Holm correction.
- Prompt-style effect: paired Wilcoxon on matched instances.
- Conflict effect: paired Wilcoxon on matched instances.
- Effect sizes: rank-biserial correlation for pairwise tests.
- Confidence intervals: 95% bootstrap CI (10,000 resamples) for CCS, FP, FN.
- Significance threshold: alpha = 0.05 (Holm-corrected where multiple comparisons apply).

## Expected Outcomes
- Support hypothesis if CCS differs materially by family and FP/FN asymmetry appears.
- Refute hypothesis if family differences are negligible and variance is low.
- Expect measurable degradation under conflict prompts.
- Expect checklist prompting to reduce both FP and FN.

## Timeline and Milestones
- Phase 0-1 (planning): complete immediately.
- Phase 2 (setup + EDA): ~20 minutes.
- Phase 3 (implementation): ~45 minutes.
- Phase 4 (experiments): ~45-70 minutes (API dependent).
- Phase 5 (analysis): ~30 minutes.
- Phase 6 (documentation + validation): ~30 minutes.
- Buffer: ~25% for retries and API failures.

## Potential Challenges
- API rate limits or temporary failures.
- Some model IDs may be unavailable.
- Ambiguous output formatting for structural rules.

Mitigation:
- Retry with backoff and response caching.
- Model fallback list and skip logic with audit trail.
- Constrain outputs with concise instructions and robust parser rules.

## Success Criteria
- End-to-end reproducible run from local scripts.
- `results/` contains raw generations, scored outputs, metrics, and plots.
- `REPORT.md` includes statistically supported conclusions about conditional consistency.
