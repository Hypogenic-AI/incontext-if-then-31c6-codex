# Downloaded Datasets

This directory contains datasets for the research project. Data files are not intended for git commits; use `datasets/.gitignore` to keep large/derived data excluded.

## Dataset 1: IFEval

### Overview
- Source: https://huggingface.co/datasets/google/IFEval
- Size: 541 examples (train)
- Format: Hugging Face Dataset
- Task: Instruction-following / verifiable constraint adherence
- Splits: train (541)
- License: See dataset card

### Download Instructions

Using Hugging Face:
```python
from datasets import load_dataset
dataset = load_dataset("google/IFEval")
dataset.save_to_disk("datasets/google_ifeval")
```

### Loading the Dataset
```python
from datasets import load_from_disk
dataset = load_from_disk("datasets/google_ifeval")
```

### Sample Data
See: `datasets/google_ifeval/samples/examples.json`

### Notes
- Core benchmark for conditional/verifiable instruction checking.
- Includes instruction IDs and kwargs suitable for rule-based checks.

## Dataset 2: Prompt Injections

### Overview
- Source: https://huggingface.co/datasets/deepset/prompt-injections
- Size: 662 examples total
- Format: Hugging Face Dataset
- Task: Robustness against instruction conflicts/injections
- Splits: train (546), test (116)
- License: See dataset card

### Download Instructions

Using Hugging Face:
```python
from datasets import load_dataset
dataset = load_dataset("deepset/prompt-injections")
dataset.save_to_disk("datasets/deepset_prompt_injections")
```

### Loading the Dataset
```python
from datasets import load_from_disk
dataset = load_from_disk("datasets/deepset_prompt_injections")
```

### Sample Data
See: `datasets/deepset_prompt_injections/samples/examples.json`

### Notes
- Useful for stress tests where local prompt instructions conflict with global/system-like instructions.
- Can quantify false-positive compliance under adversarial context.

## Additional Recommended Dataset (Not Downloaded Fully)

### Super-NaturalInstructions / Natural Instructions Variants
- Source examples: `Muennighoff/natural-instructions`
- Reason: broad instruction diversity for generating additional if-then templates.
- Recommendation: stream or subset (`train[:N]`) to avoid very large downloads.
