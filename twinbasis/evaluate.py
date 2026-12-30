"""Greedy SuperNI generation in an isolated process per checkpoint."""

import argparse
import json
import math
from pathlib import Path

import torch

from .adapters import load_adapter
from .config import check_data, digest, read, split_rows, validate, write
from .train import build_model, load_tokenizer, seed_all


def verify_seeds(cfg, engine, params):
    expected = cfg["evaluation"]["seed"]
    configs = (
        getattr(engine, "model_config", None),
        getattr(getattr(engine, "vllm_config", None), "model_config", None),
    )
    engine_values = [getattr(config, "seed", None) for config in configs if config is not None]
    sample = getattr(params, "seed", None)
    if not engine_values or any(
        type(s) is not int or s != 42 for s in [expected, sample, *engine_values]
    ):
        raise ValueError(f"Unexpected evaluation seed: {expected}, {engine_values}, {sample}")
    return {
        "training_seed": cfg["seed"],
        "evaluation_seed": expected,
        "engine_seed": engine_values[0],
        "sampling_seed": sample,
    }


def vllm_generate(cfg, rows, tokenizer, checkpoint, integrity):
    from vllm import LLM, SamplingParams, __version__

    from .inference import register

    register()
    settings = cfg["evaluation"]
    seed = settings["seed"]
    max_tokens = settings["max_new_tokens"]
    seqs = settings["max_num_seqs"]
    stop_ids = settings["eos_token_ids"]
    model = cfg["model_id"]
    architecture = {"qwen2": "TwinBasisQwen2ForCausalLM", "llama": "TwinBasisLlamaForCausalLM"}[
        cfg["model_type"]
    ]
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    engine = LLM(
        model=model,
        tokenizer=model,
        dtype="bfloat16",
        seed=seed,
        trust_remote_code=False,
        tensor_parallel_size=1,
        gpu_memory_utilization=0.85,
        max_num_seqs=seqs,
        max_model_len=max(
            5120, math.ceil((max(r["prompt_tokens"] for r in rows) + max_tokens) / 256) * 256
        ),
        max_num_batched_tokens=2048,
        enforce_eager=False,
        enable_prefix_caching=False,
        disable_log_stats=True,
        hf_overrides={
            "architectures": [architecture],
            "twinbasis_checkpoint": str(checkpoint),
            "twinbasis_sha256": integrity["adapter_sha256"],
        },
        compilation_config={
            "mode": 0,
            "cudagraph_mode": "FULL",
            "cudagraph_capture_sizes": [1, 2, 4, 8, 16, 32, 64, 128],
        },
    )
    params = SamplingParams(
        temperature=0.0,
        top_p=1.0,
        max_tokens=max_tokens,
        stop_token_ids=stop_ids,
        ignore_eos=False,
        detokenize=False,
        seed=seed,
    )
    live = engine.llm_engine
    seeds = verify_seeds(cfg, live, params)
    print("SUPERNI_SEEDS " + json.dumps(seeds), flush=True)
    for i, row in enumerate(rows):
        live.add_request(str(i), {"prompt_token_ids": row["input_ids"]}, params)

    predictions = {}
    while live.has_unfinished_requests():
        for result in live.step():
            if not result.finished:
                continue
            index = int(result.request_id)
            if not 0 <= index < len(rows):
                raise ValueError("Invalid generation index")
            row = rows[index]
            if index in predictions or list(result.prompt_token_ids) != row["input_ids"]:
                raise ValueError(f"Repeated request or changed model input for {row['id']}")
            completion = result.outputs[0]
            ids = list(completion.token_ids)
            if completion.finish_reason not in ("stop", "length"):
                raise ValueError(f"Generation did not finish normally: {completion.finish_reason}")
            stop_index = next((j for j, token in enumerate(ids) if token in stop_ids), len(ids))
            stop_id = ids[stop_index] if stop_index < len(ids) else completion.stop_reason
            visible = ids[:stop_index]
            predictions[index] = {
                "id": row["id"],
                "task_id": row["task_id"],
                "response": tokenizer.decode(
                    visible, skip_special_tokens=True, clean_up_tokenization_spaces=False
                ),
                "prompt_tokens": row["prompt_tokens"],
                "generated_tokens": len(visible),
                "returned_token_count": len(ids),
                "finish_reason": completion.finish_reason,
                "stop_token_id": stop_id if isinstance(stop_id, int) else None,
            }
    if set(predictions) != set(range(len(rows))):
        raise ValueError("Missing generation results")
    return [predictions[i] for i in range(len(rows))], {**seeds, "vllm_version": __version__}


@torch.inference_mode()
def transformers_generate(cfg, rows, tokenizer, checkpoint, pad_id, batch_size=4):
    """Portable greedy fallback. Its scores are kept separate from the vLLM runs."""
    from transformers import GenerationConfig, __version__

    settings = cfg["evaluation"]
    seed_all(settings["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg, device, evaluation=True)
    load_adapter(model, checkpoint)
    stops = settings["eos_token_ids"]
    options = GenerationConfig(
        do_sample=False,
        num_beams=1,
        use_cache=True,
        max_new_tokens=settings["max_new_tokens"],
        eos_token_id=stops,
        pad_token_id=pad_id,
        bos_token_id=tokenizer.bos_token_id,
    )
    predictions = []
    for start in range(0, len(rows), batch_size):
        batch = rows[start : start + batch_size]
        width = max(r["prompt_tokens"] for r in batch)
        ids = torch.full((len(batch), width), pad_id, device=device, dtype=torch.long)
        mask = torch.zeros_like(ids)
        for i, row in enumerate(batch):
            n = row["prompt_tokens"]
            ids[i, -n:] = torch.tensor(row["input_ids"], device=device)
            mask[i, -n:] = 1
        output = model.generate(input_ids=ids, attention_mask=mask, generation_config=options)
        for row, tokens in zip(batch, output[:, width:].cpu().tolist(), strict=True):
            end = next((j for j, t in enumerate(tokens) if t in stops), len(tokens))
            text = tokenizer.decode(
                tokens[:end], skip_special_tokens=True, clean_up_tokenization_spaces=False
            )
            predictions.append(
                dict(
                    id=row["id"],
                    task_id=row["task_id"],
                    response=text,
                    generated_tokens=end,
                    prompt_tokens=row["prompt_tokens"],
                )
            )
    return predictions, {"evaluation_seed": settings["seed"], "transformers_version": __version__}


def generate(checkpoint, data, split, output, backend):
    cfg = validate(read(checkpoint / "config.json"))
    integrity = read(checkpoint / "complete.json")
    if integrity["adapter_sha256"] != digest(checkpoint / "adapter.safetensors") or integrity[
        "config_sha256"
    ] != digest(checkpoint / "config.json"):
        raise ValueError("Checkpoint changed after training")
    manifest = check_data(cfg, data)
    tokenizer = load_tokenizer(cfg, manifest)
    # Keep reference answers out of both generation backends.
    prompts = [
        {k: r[k] for k in ("id", "task_id", "input_ids", "prompt_tokens")}
        for r in split_rows(cfg, data, split)
    ]
    if backend == "vllm":
        predictions, metadata = vllm_generate(cfg, prompts, tokenizer, checkpoint, integrity)
    else:
        predictions, metadata = transformers_generate(
            cfg, prompts, tokenizer, checkpoint, manifest["pad_token_id"]
        )
    with output.open("w", encoding="utf-8") as stream:
        for prediction in predictions:
            stream.write(json.dumps(prediction, ensure_ascii=False) + "\n")
    write(
        output.with_suffix(".json"),
        dict(
            metadata,
            checkpoint=integrity,
            split=split,
            backend=backend,
            predictions_sha256=digest(output),
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--split", choices=["validation", "test"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--backend", choices=["vllm", "transformers"], required=True)
    args = parser.parse_args()
    generate(args.checkpoint.resolve(), args.data, args.split, args.output, args.backend)


if __name__ == "__main__":
    main()
