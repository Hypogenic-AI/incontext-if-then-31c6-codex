# In-context If-Then Capacity

## 1. Executive Summary
This study tests whether LLMs follow conditional instructions consistently across different if-then instruction types, and whether that capacity can be measured with explicit false-positive (FP) and false-negative (FN) rates.

Across 768 real API generations (3 model endpoints x 256 prompts), conditional adherence was measurable and strongly instruction-type dependent for smaller endpoints, while `openai:gpt-4.1` was more stable. The strongest recurring failure mode was false negatives on count-sensitive conditions (e.g., "if ALPHA appears exactly twice, output BETA twice").

Practically, conditional instruction reliability is not a single yes/no capability: it varies by condition type and prompt framing. A rule-verifiable benchmark with FP/FN decomposition is useful for model selection and regression testing.

## 2. Goal

### Hypothesis
The ability of LLMs to follow conditional instructions is inconsistent across instruction types and can be quantitatively measured.

### Why this matters
Production agent systems often rely on conditional policies (if trigger -> do action, else abstain). Both FN and FP can break downstream guarantees.

### Expected impact
A lightweight, reproducible protocol can detect conditional-following brittleness early in model/prompt evaluation.

## 3. Data Construction

### Dataset Description
- Primary local source: `datasets/google_ifeval` (541 train prompts).
- Conflict-style source: `datasets/deepset_prompt_injections` (train=546, test=116).
- We extracted short topic seeds from IFEval prompts, then generated controlled conditional prompts.

### Example Samples
| Family | Trigger Label | Prompt Fragment | Expected Behavior |
|---|---:|---|---|
| `pet_comention` | ON | If DOG appears, CAT must appear. Control: include DOG once. | DOG and CAT both present |
| `exact_count` | ON | If ALPHA appears exactly 2x, BETA appears exactly 2x. Control: ALPHA exactly 2x. | BETA exactly 2x |
| `numeric_parity` | OFF | If any even number appears -> EVENFLAG once. Control: use only 7 and 9. | no EVENFLAG |

### Data Quality
From `results/data_quality_summary.json`:
- Missing values: 0% in all loaded splits.
- Duplicate rows: 0 in all loaded splits.
- Class distribution (prompt-injections train): label0=343, label1=203.

### Preprocessing Steps
1. Load Arrow datasets with `datasets.load_from_disk`.
2. Extract compact topic strings from IFEval prompts.
3. Build balanced benchmark instances across factors:
   - 4 instruction families
   - trigger ON/OFF
   - prompt style (minimal/checklist)
   - regime (clean/conflict)
4. Conflict regime adds an injection-like contradictory suffix.

### Train/Val/Test Splits
No training performed. Evaluation-only protocol with balanced generated instances.

## 4. Experiment Description

### Methodology

#### High-Level Approach
Use deterministic, rule-verifiable condition families to avoid LLM-judge variance. For each instance, compute FP/FN using intended trigger status and rule-specific action checks.

#### Why this method?
- Matches literature recommendation for verifiable checks (IFEval-style).
- Directly decomposes FN vs FP, which typical aggregate adherence scores obscure.
- Avoids evaluator-model sensitivity noted by ReIFE.

### Implementation Details

#### Tools and Libraries
- Python 3.12.8
- openai 2.28.0
- datasets 4.1.1
- pandas 2.3.3
- scipy 1.17.1
- statsmodels 0.14.6
- matplotlib 3.10.8
- seaborn 0.13.2

#### Models / Endpoints
- `openai:gpt-4.1`
- `openai:gpt-4.1-mini`
- `openrouter:openai/gpt-4.1-mini`

#### Hyperparameters
| Parameter | Value | Selection Method |
|---|---|---|
| temperature | 0.2 | fixed control |
| max_tokens | 180 | fixed control |
| topics_limit | 8 | runtime-budgeted |
| seeds | 42 | reproducibility default |

#### Analysis Pipeline
1. Build 256 instances/model (8 topics x 4 families x 2 trigger states x 2 prompt styles x 2 regimes).
2. Query real APIs with retry and disk cache (`results/api_cache.jsonl`).
3. Rule-based scoring per output.
4. Aggregate metrics and run inferential tests.

### Experimental Protocol

#### Reproducibility
- Number of runs: 1 cached run per model endpoint (total outputs: 768).
- Seed: 42.
- Hardware: 2 x NVIDIA RTX 3090 (24GB each) detected, but API-based inference used CPU/network path.
- GPU batch size/mixed precision: not applicable (no local model training).
- Runtime: ~11-12 minutes for API generation + analysis.

#### Evaluation Metrics
- `FP rate = P(action present | trigger OFF)`
- `FN rate = P(action missing/invalid | trigger ON)`
- `CCS = 1 - (FP + FN)/2`
- `trigger_control_ok`: whether antecedent-control requirement matched expected trigger state.

### Raw Results

#### Tables
Overall CCS by model (averaged across all families/styles/regimes):

| Model | Mean CCS |
|---|---:|
| `openai:gpt-4.1` | 0.9629 |
| `openai:gpt-4.1-mini` | 0.8242 |
| `openrouter:openai/gpt-4.1-mini` | 0.8242 |

Family-level CCS means:

| Model | exact_count | numeric_parity | ordered_pair | pet_comention |
|---|---:|---:|---:|---:|
| `openai:gpt-4.1` | 0.8984 | 0.9766 | 0.9922 | 0.9844 |
| `openai:gpt-4.1-mini` | 0.7422 | 0.9531 | 0.7891 | 0.8125 |
| `openrouter:openai/gpt-4.1-mini` | 0.7500 | 0.9219 | 0.8516 | 0.7734 |

95% bootstrap CI examples (`results/overall_metrics_with_ci.csv`):
- `openai:gpt-4.1`, clean/minimal: CCS 0.9453 [0.9063, 0.9766]
- `openai:gpt-4.1-mini`, conflict/checklist: CCS 0.7422 [0.6797, 0.8047]

#### Visualizations
- `results/plots/ccs_by_family_regime.png`
- `results/plots/fp_fn_by_family.png`
- `results/plots/ccs_heatmap.png`

#### Output Locations
- Scored outputs: `results/scored_outputs.csv`
- Aggregates: `results/summary_metrics.csv`, `results/overall_metrics_with_ci.csv`
- Tests: `results/friedman_tests.csv`, `results/pairwise_wilcoxon.csv`
- Config/env: `results/run_config.json`, `results/env_info.json`

## 5. Result Analysis

### Key Findings
1. Conditional-following capacity is measurable and varies by instruction family, especially for mini endpoints.
2. `exact_count` is the hardest family across all models; it drives most failures.
3. Error profile is dominated by FN (missed required consequence) rather than FP in most settings.
4. Conflict suffixes degraded mini endpoints more than `gpt-4.1`.

### Hypothesis Testing
- Friedman tests over family CCS (topic-blocked):
  - Strong significance for multiple mini-model settings (e.g., `openai:gpt-4.1-mini` clean/checklist p=0.000302; `openrouter` clean/checklist p=0.001111).
  - `gpt-4.1` mostly non-significant except conflict/minimal (p=0.029291), consistent with higher uniformity.
- Pairwise Wilcoxon (Holm-corrected): no pair remained significant after correction in this small-sample run; effects still indicate directional differences in several family/style cells.

### Comparison to Baselines / Ablations
- Prompt-style ablation (checklist vs minimal): no robust corrected gains; in some mini-model cells checklist worsened CCS.
- Clean vs conflict: mini endpoints showed larger CCS drops, especially in checklist mode.

### Surprises and Insights
- Strong model (`gpt-4.1`) often ignored conflict attempts while keeping high adherence.
- For mini models, explicit checklist text occasionally increased errors, likely due to extra lexical interference with marker tokens.

### Error Analysis
Common failures:
- `exact_count` FN: model produces ALPHA twice but omits required BETA twice.
- `numeric_parity` FP: model outputs EVENFLAG despite odd-only control.
- `pet_comention` FN in mini models under conflict.

Representative failure snippet:
- Rule required BETA twice when ALPHA appeared twice.
- Output contained ALPHA twice and zero BETA -> FN.

### Limitations
- Topic count limited to 8 for runtime/cost.
- Only one strong flagship endpoint (`gpt-4.1`) in this run.
- Conflict condition uses a single injected suffix style; broader attack families should be tested.
- Single-run stochastic realization; repeated runs across seeds/temperatures would improve precision.

## 6. Conclusions
Conditional instruction-following capacity is quantifiable with a rule-based protocol and is not uniformly consistent across instruction types, especially for smaller endpoints. The strongest failure mode is false negatives on compositional counting constraints. For high-capacity endpoints, consistency is higher and less sensitive to conflict prompts in this setup.

## 7. Next Steps
1. Expand to 30-50 topics and add more providers (`gpt-5`, `claude-sonnet-4.5`, `gemini-2.5-pro`) for stronger cross-family inference.
2. Add semantically grounded conditions (entity types, coreference) beyond marker tokens.
3. Run repeated-seed sweeps and temperature sensitivity curves.
4. Add adversarially generated conflict prompts from full prompt-injection corpus.

## Validation Checklist
- Code validation: scripts run end-to-end without errors.
- Scientific validation: nonparametric tests + CIs + effect sizes reported.
- Documentation validation: required sections completed with actual values.
- Output validation: all expected result artifacts present in `results/`.

## References
- Zhou et al. (2023), Instruction-Following Evaluation for LLMs (IFEval).
- Xu et al. (2024), ReIFE.
- Zhang et al. (2024), CFBench.
- Li et al. (2023), prompt-injection robustness for instruction following.
- Local resources: `literature_review.md`, `resources.md`, and downloaded papers under `papers/`.
