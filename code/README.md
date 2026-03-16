# Cloned Repositories

## Repo 1: ReIFE
- URL: https://github.com/yale-nlp/ReIFE
- Purpose: Meta-evaluation framework for instruction-following evaluators.
- Location: `code/reife/`
- Key files: `run.py`, `run.sh`, `meta_eval.py`, `configs/`, `data/`
- Notes: Supports protocol/model-level analysis and is directly useful for evaluator consistency studies.

## Repo 2: ICL Alignment
- URL: https://github.com/tml-epfl/icl-alignment
- Purpose: Code for in-context alignment experiments from "Is In-Context Learning Sufficient...".
- Location: `code/icl-alignment/`
- Key files: `run_scripts/`, `src/`, `urial_prompts/`
- Notes: Useful for reproducing ICL-vs-SFT behavior on instruction-following benchmarks.

## Repo 3: Self-Instruct
- URL: https://github.com/yizhongw/self-instruct
- Purpose: Data generation pipeline for synthetic instruction-tuning.
- Location: `code/self-instruct/`
- Key files: `scripts/generate_instructions.sh`, `scripts/generate_instances.sh`, `data/`
- Notes: Useful for generating new conditional instruction templates and tuning data.

## Repo 4: AlpacaEval
- URL: https://github.com/tatsu-lab/alpaca_eval
- Purpose: Instruction-following evaluation toolkit and leaderboard-compatible scoring.
- Location: `code/alpaca-eval/`
- Key files: `README.md`, `src/alpaca_eval/`, `scripts/`
- Notes: Provides standardized evaluation CLI and model-vs-reference comparisons.

## Repo 5: Google Research (IFEval module only)
- URL: https://github.com/google-research/google-research
- Purpose: Official IFEval evaluation code.
- Location: `code/google-research/instruction_following_eval/`
- Key files: `evaluation_main.py`, `evaluation_lib.py`, `instructions.py`, `run.sh`
- Notes: Cloned with sparse checkout to keep only `instruction_following_eval`.
