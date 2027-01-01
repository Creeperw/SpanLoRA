# Reproducing the eight-task experiment

## Data

Use the [Natural Instructions task files](https://github.com/allenai/natural-instructions/tree/55a365637381ce7f3748fa2eac7aef1a113bbb82/tasks)
from commit `55a365637381ce7f3748fa2eac7aef1a113bbb82`. Copy the eight JSON files
listed in [prepare.py](../twinbasis/prepare.py) into `data/tasks`. Place the
original SQuAD 1.1 [training](https://rajpurkar.github.io/SQuAD-explorer/dataset/train-v1.1.json)
and [development](https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v1.1.json)
files in `data/squad`. The split builder uses the SQuAD article titles to
keep questions from the same article together.

The study uses eight tasks drawn from seven sources. It creates its own
within-task splits, with grouping and deterministic shuffling. The builder
checks the example order and references against the original split hashes.

| ID | Source and task | Primary metric | Train | Validation | Test |
| --- | --- | --- | ---: | ---: | ---: |
| 075 | SQuAD 1.1 reading comprehension | Token F1 | 5,198 | 650 | 650 |
| 1219 | TED English to Spanish | Corpus BLEU | 5,124 | 641 | 640 |
| 1420 | MathQA general | Accuracy | 5,162 | 645 | 645 |
| 1423 | MathQA geometry | Accuracy | 2,097 | 262 | 262 |
| 288 | Gigaword headlines | ROUGE-L | 1,547 | 193 | 193 |
| 512 | Twitter emotion | Accuracy | 2,743 | 343 | 343 |
| 835 | Mathematics Dataset answer generation | Accuracy | 3,188 | 399 | 398 |
| 861 | ASDiv addition and subtraction | Accuracy | 677 | 85 | 84 |
| **Total** | | | **25,736** | **3,218** | **3,215** |

The macro score averages the eight primary metrics after converting each
to a 0–100 scale. Each task receives weight 1/8. See [scoring.py](../twinbasis/scoring.py)
for answer parsing and multi-reference handling.

## Tokenization

Use [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)
or [Llama-3.2-3B-Instruct](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct).
Arrange access to the model files under their respective terms. Model weights
and raw datasets are external to this repository.

```bash
python -m twinbasis.prepare --tasks data/tasks --squad data/squad \
  --model Qwen/Qwen2.5-1.5B-Instruct --output data/qwen
python -m twinbasis.prepare --tasks data/tasks --squad data/squad \
  --model meta-llama/Llama-3.2-3B-Instruct --output data/llama
```

For an existing copy of the exact untokenized split, substitute `--data DIR`
for `--tasks ... --squad ...`. The directory must contain train, validation
and test JSONL files plus separate validation and test reference files.
A local model directory can replace a model ID. Pass the same directory
as `--model` when starting training.

Each training example supervises the first reference and the assistant's end
token only. The Llama template uses the fixed date string `03 Dec 2026`.
Preparation checks the original token hashes for both backbones. If a hash
differs, check the task files, tokenizer revision and template. Evaluation
sends only the prompt token IDs to the generation engine. Scoring joins the
responses with references in the original question order.

## Training

The [four recipes](../configs/) use three epochs of AdamW, learning rate
0.0003, weight decay 0, cosine decay, 3% warmup, gradient clipping at 1,
NEFTune noise strength 2 and adapter dropout 0.05. Each optimizer step
averages the supervised-token loss across up to eight microbatches of eight
examples. The final update of each epoch uses the remaining examples.
Training uses a frozen BF16 backbone and FP32 adapter parameters. The loss
head is evaluated in chunks to control peak memory without storing a second
activation graph.

Install the reference backend as described in the [README](../README.md).
Run this Bash loop for one recipe. Each seed uses its own output directory.
For Llama, change both the recipe and the prepared data directory.

```bash
recipe=qwen15b_rank16
for seed in 42 65 121 18 605
do
  python -m twinbasis.run --config "configs/${recipe}.json" --data data/qwen \
    --seed "$seed" --output "runs/${recipe}/${seed}" || exit 1
done
```

The training seed controls initialization and data shuffling. The generation
engine and sampler use seed 42 for all runs. Validation and test use greedy
decoding with up to 2,048 new tokens. Each vLLM worker checks the adapter
weights and reads the evaluation PAS coefficient. If the environment sets
`VLLM_PLUGINS`, include `spanlora` in the list. The legacy `twinbasis` plugin
name is also accepted for existing installations. The vLLM integration uses
single-device execution, unquantized Q/K/V projections and reference
RMSNorm, rotary embedding and SiLU operations.

## Outputs

Each run stores the configuration, training metrics and epoch checkpoints
at steps 403, 806 and 1,209. Validation uses all 3,218 examples per checkpoint.
Ties go to the earlier step. The selected checkpoint generates answers for
all 3,215 test examples. See `selection.vllm.json` and `result.vllm.json`
for the chosen checkpoint and scores. Predictions and task metrics live
under the corresponding checkpoint and backend.

A checkpoint contains `adapter.safetensors`, `config.json` and `complete.json`.
Only seven learned tensors per projection are saved. The loader requires
exact keys, shapes and FP32 values. Older research snapshots with auxiliary
buffers need conversion before loading. The training command starts a new
run in an empty directory. The evaluation stage can reuse completed predictions
when the backend, split, weights, settings and hashes match. It cannot resume
an interrupted optimizer step.

## Verification scope

The offline tests cover the adapter, packed projection arithmetic, data
format, scoring, checkpoint selection and tiny-model training and generation.
The vLLM recipe targets version 0.22.0. Its plugin still needs an end-to-end
GPU run for this release. Greedy generations can differ across backends and
hardware. Use one backend throughout a comparison.
