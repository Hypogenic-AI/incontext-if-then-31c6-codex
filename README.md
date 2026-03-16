# In-context If-Then Capacity

This project evaluates how reliably LLMs follow conditional (if-then) instructions and whether failures are consistent across instruction families. The evaluation is fully rule-verifiable and reports false positives, false negatives, and a Conditional Capacity Score (CCS).

## Key Findings
- Conditional capacity is measurable and varies by instruction type, especially on mini endpoints.
- `exact_count` conditions are the most brittle family across models.
- Errors are mostly false negatives (missed required actions), not false positives.
- `openai:gpt-4.1` was substantially more stable (mean CCS 0.9629) than mini endpoints (0.8242).

## Reproduce
1. Create/activate env:
```bash
uv venv
source .venv/bin/activate
uv add pandas numpy scipy matplotlib seaborn tqdm openai datasets pyarrow statsmodels python-dotenv
```
2. Run experiments:
```bash
python src/run_experiment.py --topics-limit 8
```
3. Run analysis:
```bash
python src/analyze_results.py
```

## File Structure
- `planning.md`: motivation, novelty, preregistered analysis plan.
- `src/run_experiment.py`: benchmark generation + API evaluation + scoring.
- `src/analyze_results.py`: statistical tests + confidence intervals + plots.
- `results/`: scored outputs, metrics tables, test outputs, and figures.
- `REPORT.md`: full research report.

See `REPORT.md` for full methodology, statistics, limitations, and next steps.
