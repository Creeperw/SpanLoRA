# Latest ablations

This directory contains only the current formal ablation protocol. Historical
baseline implementations and pre-simplification branches are intentionally excluded.

## PAS pairing

The PAS ablation uses the Qwen2.5-1.5B rank-16 TwinBasis recipe and changes
only the PAS coefficient. The backbone, Q/K/V targets, branch ranks, scaling,
optimizer, batch schedule, dropout, NEFTune noise, sequence limits, data split,
training seeds and checkpoint selection are unchanged.

| Recipe | Training PAS | Evaluation PAS | Config |
| --- | ---: | ---: | --- |
| TwinBasis + PAS | 0.10 | 0.10 | [`qwen15b_rank16.json`](../configs/qwen15b_rank16.json) |
| TwinBasis without PAS | 0.00 | 0.00 | [`qwen15b_rank16_twinbasis_pas_off.json`](../configs/qwen15b_rank16_twinbasis_pas_off.json) |

Run either condition over the five prespecified training seeds with
[`run_ablation_seeds.sh`](../scripts/run_ablation_seeds.sh).

```bash
scripts/run_ablation_seeds.sh configs/qwen15b_rank16.json data/qwen vllm runs/ablations
scripts/run_ablation_seeds.sh configs/qwen15b_rank16_twinbasis_pas_off.json data/qwen vllm runs/ablations
```

The script creates one directory per seed. `twinbasis.run` performs the normal
three-checkpoint validation selection and evaluates the selected checkpoint on
the held-out test split. The generation engine and sampler remain fixed at seed
42 for every training seed.

## Qwen basis-sharing ablations

The Qwen2.5-1.5B rank-16 structural controls use equal width 4 in all four
branches for the fully shared condition. The two PAS settings are separate
recipes, so the structural comparison does not silently change the routing
coefficient.

| Recipe | Basis groups | Branch ranks for Q/K/V | Train / eval PAS | Parameters |
| --- | --- | --- | --- | ---: |
| Four-way shared | 0+0+0+0 | 4+4+4+4 | 0.10 / 0.10 or 0 / 0 | 2,809,856 |
| TwinBasis (3+1) | 0+1+1+1 | 7+3+3+3 / 3+3+3+3 / 3+3+3+3 | 0.10 / 0.10 | 2,752,512 |

The fully shared recipes are [`qwen15b_rank16_shared4_pas_on.json`](../configs/ablations/qwen15b_rank16_shared4_pas_on.json)
and [`qwen15b_rank16_shared4_pas_off.json`](../configs/ablations/qwen15b_rank16_shared4_pas_off.json).
The four-independent condition is not included in this release because it has
no checked-in formal recipe or result.

## Llama core basis ablations

The latest Llama-3.2-3B rank-16 core ablations use the same Q/K/V targets,
training schedule, dropout, NEFTune noise and checkpoint protocol as the main
recipe. The grouped adapter format makes the output-basis allocation explicit.

| Recipe | Basis groups | Q/K/V branch ranks | Train / eval PAS | Parameters |
| --- | --- | --- | --- | ---: |
| 3+1, PAS off | 0+1+1+1 | 7+3+3+3 / 3+3+3+3 / 3+3+3+3 | 0 / 0 | 5,677,056 |
| Four-way shared, PAS on | 0+0+0+0 | 4+4+4+4 for Q/K/V | 0.15 / 0.10 | 5,734,400 |
| Four-way shared, PAS off | 0+0+0+0 | 4+4+4+4 for Q/K/V | 0 / 0 | 5,734,400 |

The corresponding recipes are in [`configs/ablations`](../configs/ablations).
Run one recipe with the same helper script and the Llama SuperNI data.

```bash
scripts/run_ablation_seeds.sh \
  configs/ablations/llama3b_rank16_core_shared_pas.json \
  data/llama vllm runs/ablations
```

The four-way shared recipes use a slightly different parameter count because
the equal-width rank allocation is an explicit structural ablation. It is
reported as such rather than silently relabelled as the main rank-16 budget.
