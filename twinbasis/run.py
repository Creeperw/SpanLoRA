"""Train one seed, select by validation macro score and test the selected adapter."""

import argparse
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

from .config import (
    COUNTS,
    SHAPES,
    adapter_tensor_count,
    check_data,
    digest,
    read,
    split_rows,
    validate,
    write,
)
from .scoring import score


def check_backend(backend):
    # Fail before committing GPU time if the evaluation environment is incomplete.
    from rouge_score import rouge_scorer  # noqa: F401
    from sacrebleu.metrics import BLEU  # noqa: F401

    if backend == "vllm":
        from .inference import register
        from vllm import LLM, SamplingParams  # noqa: F401
        from .vllm_model import SpanLoRALlamaForCausalLM, SpanLoRAQwen2ForCausalLM  # noqa: F401

        register()
        if not shutil.which("ninja"):
            raise RuntimeError("Install ninja on PATH before running the vLLM recipe")


def checkpoints(cfg, root):
    t = cfg["training"]
    per_epoch = math.ceil(
        COUNTS["train"] / (t["micro_batch_size"] * t["gradient_accumulation_steps"])
    )
    result = []
    for epoch in range(1, t["epochs"] + 1):
        step = epoch * per_epoch
        path = root / f"checkpoint-{step:06d}"
        expected = {
            "step": step,
            "adapter_sha256": digest(path / "adapter.safetensors"),
            "config_sha256": digest(path / "config.json"),
        }
        if read(path / "config.json") != cfg or read(path / "complete.json") != expected:
            raise ValueError(f"Mismatched or incomplete checkpoint: {path}")
        result.append(path)
    return result


def verify_mount(log, cfg, integrity):
    layers = SHAPES[cfg["model_type"]][2]
    expected = dict(
        sha256=integrity["adapter_sha256"],
        config_sha256=integrity["config_sha256"],
        layers=layers,
        sites=layers * 3,
        tensors=layers * 3 * adapter_tensor_count(cfg["adapter"]),
        pas_lambda=cfg["evaluation"]["pas_lambda"],
    )
    markers = ("SPANLORA_LOADED ", "TWINBASIS_LOADED ")
    with log.open(encoding="utf-8", errors="replace") as stream:
        reports = []
        for line in stream:
            marker = next((value for value in markers if value in line), None)
            if marker is not None:
                reports.append(json.JSONDecoder().raw_decode(line.split(marker, 1)[1])[0])
    if reports != [expected]:
        raise ValueError(f"Unverified worker adapter. Check {log}")


def evaluate_checkpoint(path, cfg, data, split, backend):
    output = path / backend
    output.mkdir(exist_ok=True)
    pred = output / f"{split}.jsonl"
    receipt = pred.with_suffix(".json")
    log = pred.with_suffix(".log")
    integrity = read(path / "complete.json")
    if not receipt.exists():
        # A new process frees the previous model and its CUDA graph before the next epoch.
        cmd = [
            sys.executable,
            "-m",
            "twinbasis.evaluate",
            "--checkpoint",
            str(path),
            "--data",
            str(data),
            "--split",
            split,
            "--output",
            str(pred),
            "--backend",
            backend,
        ]
        print(f"Generating {split} predictions for {path.name}. Log at {log}", flush=True)
        with log.open("w", encoding="utf-8") as f:
            subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, check=True)
    metadata = read(receipt)
    if (
        metadata["checkpoint"] != integrity
        or metadata["split"] != split
        or metadata["backend"] != backend
        or metadata["evaluation_seed"] != 42
        or metadata["predictions_sha256"] != digest(pred)
    ):
        raise ValueError(f"Stale evaluation artifact: {receipt}")
    if backend == "vllm":
        if metadata["engine_seed"] != 42 or metadata["sampling_seed"] != 42:
            raise ValueError("Unexpected generation seed")
        verify_mount(log, cfg, integrity)
    rows = split_rows(cfg, data, split)
    with pred.open(encoding="utf-8") as stream:
        for row, answer in zip(rows, map(json.loads, stream), strict=True):
            if (row["id"], row["task_id"]) != (answer["id"], answer["task_id"]):
                raise ValueError("Prediction order or split mismatch")
            row["response"] = answer["response"]
    metrics = score(rows)
    write(output / f"{split}.metrics.json", metrics)
    print(f"{path.name} {split} {metrics['macro_primary_0_100']:.4f}", flush=True)
    return metrics["macro_primary_0_100"]


def select_and_test(root, data, backend):
    cfg = validate(read(root / "config.json"))
    check_data(cfg, data)
    paths = checkpoints(cfg, root)
    scores = [evaluate_checkpoint(p, cfg, data, "validation", backend) for p in paths]
    # Python's max returns the earliest maximum. Paths are in increasing step order.
    best = paths[max(range(len(paths)), key=scores.__getitem__)]
    selection = dict(
        seed=cfg["seed"],
        backend=backend,
        selected_checkpoint=best.name,
        validation={p.name: s for p, s in zip(paths, scores)},
    )
    write(root / f"selection.{backend}.json", selection)
    test = evaluate_checkpoint(best, cfg, data, "test", backend)
    write(root / f"result.{backend}.json", dict(selection, test_macro=test))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("all", "train", "evaluate"), default="all")
    parser.add_argument("--config", type=Path, help="JSON training recipe")
    parser.add_argument("--model", help="Override the model ID with a local model directory")
    parser.add_argument("--data", required=True, type=Path, help="Tokenized split directory")
    parser.add_argument(
        "--output", required=True, type=Path, help="One directory per recipe and seed"
    )
    parser.add_argument("--seed", type=int, help="Initialization and data-order seed")
    parser.add_argument("--backend", choices=("vllm", "transformers"), default="vllm")
    args = parser.parse_args()
    if args.stage == "evaluate":
        if args.config or args.model or args.seed is not None:
            parser.error("Evaluation reads its configuration and seed from --output")
    else:
        if not args.config:
            parser.error("Training requires --config")
        cfg = validate(read(args.config))
        cfg["seed"] = 42 if args.seed is None else args.seed
        if args.model:
            cfg["model_id"] = str(Path(args.model).resolve(strict=True))
        cfg["manifest_sha256"] = digest(args.data / "manifest.json")
        check_data(cfg, args.data)
    if args.stage != "train":
        check_backend(args.backend)
    if args.stage != "evaluate":
        from .train import train

        train(cfg, args.data, args.output)
    if args.stage != "train":
        select_and_test(args.output, args.data, args.backend)


if __name__ == "__main__":
    main()
