# SpanLoRA

This repository contains the current SpanLoRA implementation and its PAS
router. It does not include historical baseline or ablation implementations.
SpanLoRA routes each token through four low-rank branches. Three branches
learn separate input factors and share one output basis. A fourth has its own
output basis. PAS adjusts the four router logits using the activation energy of
the current token.

The Python import path remains `twinbasis` so existing checkpoints and scripts
continue to work. New vLLM architecture names and logs use `SpanLoRA`.

[Adapter implementation](twinbasis/adapters.py) · [Method](docs/method.md) · [Data and reproduction](docs/reproduction.md) · [Latest ablations](docs/ablations.md) · [FLAN v2 data](docs/flan_v2.md)

## Experiments

Each recipe adapts the Q, K and V projections in all 28 transformer layers.
The budget label is the rank of the reference LoRA experiment. The widths
below specify the actual branch ranks.

| Recipe | Independent Q/K/V | Shared width | Train / eval PAS | Trainable parameters |
| --- | --- | --- | --- | ---: |
| [Qwen2.5-1.5B-Instruct, rank 8](configs/qwen15b_rank8.json) | 1 / 2 / 2 | 1 | 0.15 / 0.15 | 1,247,232 |
| [Qwen2.5-1.5B-Instruct, rank 16](configs/qwen15b_rank16.json) | 7 / 3 / 3 | 3 | 0.15 / 0.15 | 2,752,512 |
| [Llama-3.2-3B-Instruct, rank 8](configs/llama3b_rank8.json) | 1 / 2 / 2 | 1 | 0.15 / 0.15 | 2,580,480 |
| [Llama-3.2-3B-Instruct, rank 16](configs/llama3b_rank16.json) | 7 / 3 / 3 | 3 | 0.15 / 0.15 | 5,677,056 |

## Quick start

Run from this checkout in a Python 3.10+ environment. CPU tests use tiny
randomly initialized models and require no pretrained weights.

```bash
python -m pip install -e '.[test]'
python -m twinbasis.config configs/*.json
python -m pytest -q
```

To attach the adapter to a Transformers model in your own training loop,
load the backbone in its intended dtype before injecting the adapter.

```python
from transformers import AutoModelForCausalLM
from twinbasis.adapters import inject_adapters, parameter_report
from twinbasis.config import read

cfg = read("configs/qwen15b_rank8.json")
model = AutoModelForCausalLM.from_pretrained(cfg["model_id"], dtype="auto")
inject_adapters(model, cfg["adapter"])
model.train()
print(parameter_report(model))
```

## Train and evaluate

For the reference backend use a separate Linux environment with a single
BF16-capable CUDA GPU. Install the package so spawned vLLM workers can find
the model plugin. Obtain the [eight task files and SQuAD metadata](docs/reproduction.md#data)
before running the following commands.

```bash
python -m pip install -e '.[vllm]'
python -m twinbasis.prepare --tasks data/tasks --squad data/squad \
  --model Qwen/Qwen2.5-1.5B-Instruct --output data/qwen
python -m twinbasis.run --config configs/qwen15b_rank8.json \
  --data data/qwen --seed 42 --output runs/qwen15b_rank8/42
```

Run the complete five-seed sweep with the checked-in helper script.

```bash
scripts/run_seeds.sh qwen15b_rank16 data/qwen vllm runs
```

The runner trains one seed, compares all three checkpoints on the validation
set, and evaluates the winner on the test set. To continue after an interrupted
evaluation, use the same directory and select the evaluation stage.

```bash
python -m twinbasis.run --stage evaluate --data data/qwen --output runs/qwen15b_rank8/42
```

Use `--stage train` for training alone. Use `--backend transformers` for portable
greedy evaluation. Outputs from the two inference engines are kept separate.
See the [reproduction guide](docs/reproduction.md) for seed sweeps, data access,
checkpoint contents and validation limits.
