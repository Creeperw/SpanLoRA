"""Experiment settings, model dimensions and split integrity checks."""

import argparse
import hashlib
import json
import math
from pathlib import Path

from .prepare import SPLIT_SHA256
from .scoring import PRIMARY

# Input width, Q/K/V output widths, depth.
SHAPES = {
    "qwen2": (1536, (1536, 256, 256), 28),
    "llama": (3072, (3072, 1024, 1024), 28),
}
TARGETS = ("q_proj", "k_proj", "v_proj")
COUNTS = {"train": 25736, "validation": 3218, "test": 3215}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def parameter_count(cfg):
    d, outputs, layers = SHAPES[cfg["model_type"]]
    spec = cfg["adapter"]
    ranks = spec["common_rank_by_target"]
    r = spec["private_rank"]
    return layers * sum(
        ranks[name] * (d + out) + r * (3 * d + out) + 4 * d for name, out in zip(TARGETS, outputs)
    )


def validate(cfg):
    spec, train, ev = cfg["adapter"], cfg["training"], cfg["evaluation"]
    ranks = spec["common_rank_by_target"]
    if tuple(spec["target_modules"]) != TARGETS or set(ranks) != set(TARGETS):
        raise ValueError("The experiment requires all three Q/K/V projections")
    sizes = [
        *ranks.values(),
        spec["private_rank"],
        train["epochs"],
        train["micro_batch_size"],
        train["gradient_accumulation_steps"],
        train["max_sequence_length"],
        train["loss_chunk_tokens"],
        ev["max_new_tokens"],
        ev["max_num_seqs"],
    ]
    if any(type(x) is not int or x < 1 for x in sizes):
        raise ValueError("Ranks and training/generation sizes must be positive integers")
    if type(ev["seed"]) is not int or ev["seed"] != 42:
        raise ValueError("Generation requires evaluation.seed=42")
    for x in (spec["pas_lambda"], ev["pas_lambda"], train["neftune_noise_alpha"]):
        if not math.isfinite(x) or x < 0:
            raise ValueError("Invalid routing or training noise coefficient")
    if not 0 <= spec["dropout"] < 1 or not 0 <= train["warmup_ratio"] <= 1:
        raise ValueError("Invalid dropout or warmup fraction")
    for x in (spec["alpha"], spec["pas_eps"], train["learning_rate"], train["max_grad_norm"]):
        if not math.isfinite(x) or x <= 0:
            raise ValueError("Expected a positive finite value")
    count = parameter_count(cfg)
    if count != cfg["expected_trainable_parameters"]:
        raise ValueError(f"Rank allocation yields {count:,} trainable parameters")
    return cfg


def check_data(cfg, data):
    manifest = read(data / "manifest.json")
    if manifest["source_sha256"] != SPLIT_SHA256 or manifest["counts"] != COUNTS:
        raise ValueError("Unexpected SuperNI data or split sizes")
    if manifest["generation_stop_ids"] != cfg["evaluation"]["eos_token_ids"]:
        raise ValueError("Data was prepared for a different tokenizer")
    if "manifest_sha256" in cfg and cfg["manifest_sha256"] != digest(data / "manifest.json"):
        raise ValueError("Data manifest changed since training")
    return manifest


def split_rows(cfg, data, split):
    manifest = check_data(cfg, data)
    path = data / f"{split}.jsonl"
    if digest(path) != manifest["output_sha256"][path.name]:
        raise ValueError(f"Modified inputs in {path}")
    with path.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    if (
        len(rows) != COUNTS[split]
        or len({r["id"] for r in rows}) != len(rows)
        or {r["task_id"] for r in rows} != set(PRIMARY)
    ):
        raise ValueError(f"Incomplete or duplicate {split} data")
    for row in rows:
        ids, p = row["input_ids"], row["prompt_tokens"]
        if split == "train":
            end = p + row["response_tokens"]
            if (
                not 0 < p < end <= len(ids) <= cfg["training"]["max_sequence_length"]
                or ids[end - 1] != manifest["eos_token_id"]
                or row["labels"] != [-100] * p + ids[p:end] + [-100] * (len(ids) - end)
            ):
                raise ValueError(f"Invalid supervision for {row['id']}")
        elif not ids or len(ids) != p or "labels" in row:
            raise ValueError(f"Unexpected generation prefix for {row['id']}")
    return rows


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("configs", nargs="+", type=Path)
    for path in cli.parse_args().configs:
        cfg = validate(read(path))
        spec = cfg["adapter"]
        scales = [spec["alpha"] / spec["common_rank_by_target"][t] for t in TARGETS]
        print(
            f"{path.name} | {parameter_count(cfg):,} parameters | Q/K/V {scales} "
            f"| shared {spec['alpha'] / spec['private_rank']} "
            f"| PAS train {spec['pas_lambda']} eval {cfg['evaluation']['pas_lambda']}"
        )


if __name__ == "__main__":
    main()
