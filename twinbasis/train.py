"""Single-device training with an FP32 adapter on a frozen BF16 model."""

import hashlib
import json
import math
import random
from contextlib import nullcontext

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup
from transformers.integrations.neftune import activate_neftune, deactivate_neftune

from .adapters import inject_adapters, parameter_report, save_adapter
from .config import SHAPES, check_data, digest, split_rows, write


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def activate_training_noise(model, cfg):
    """Use the installed Transformers NEFTune hook, without updating embeddings.

    The hook perturbs embedding outputs only when the embedding module is in
    training mode. It covers prompt and response positions, following the
    standard implementation; it does not change which labels contribute to CE.
    """
    alpha = cfg.get("neftune_noise_alpha")
    if alpha is None or alpha == 0:
        return None
    if (
        isinstance(alpha, bool)
        or not isinstance(alpha, (int, float))
        or not math.isfinite(alpha)
        or alpha < 0
    ):
        raise ValueError("Invalid NEFTune alpha")
    embeddings = model.get_input_embeddings()
    if hasattr(embeddings, "neftune_noise_alpha"):
        raise RuntimeError("NEFTune is already active; refusing duplicate noise hooks")
    return activate_neftune(model, float(alpha))


def deactivate_training_noise(model, handle):
    if handle is not None:
        deactivate_neftune(model, handle)


def make_batch(rows, pad_id, device):
    length = max(len(r["input_ids"]) for r in rows)
    ids = torch.full((len(rows), length), pad_id, dtype=torch.long)
    labels = torch.full_like(ids, -100)
    attention = torch.zeros_like(ids)
    for i, row in enumerate(rows):
        n = len(row["input_ids"])
        ids[i, :n] = torch.tensor(row["input_ids"])
        labels[i, :n] = torch.tensor(row["labels"])
        attention[i, :n] = 1
    return {
        "input_ids": ids.to(device),
        "labels": labels.to(device),
        "attention_mask": attention.to(device),
    }


def causal_loss_sum(model, batch, chunk_tokens=256):
    """Exactly the usual shifted-token CE, without full [B,T,vocab] logits.

    Frozen LM head, selected supervised positions, recomputed head chunks in
    backward. This is a memory implementation choice.
    """
    hidden = model.model(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
        use_cache=False,
        return_dict=True,
    ).last_hidden_state
    labels = batch["labels"][:, 1:]
    valid = labels.ne(-100)
    hidden = hidden[:, :-1][valid]
    targets = labels[valid]
    if targets.numel() == 0:
        raise ValueError("No supervised tokens")

    def head_loss(h, y):
        return F.cross_entropy(model.lm_head(h).float(), y, reduction="sum")

    total = hidden.new_zeros((), dtype=torch.float32)
    for start in range(0, targets.numel(), chunk_tokens):
        h, y = hidden[start : start + chunk_tokens], targets[start : start + chunk_tokens]
        total = total + head_loss(h, y)
    return total, targets.numel()


def mixed_context(device):
    return torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else nullcontext()


def epoch_order(n, seed, epoch):
    order = list(range(n))
    random.Random(seed + epoch).shuffle(order)
    return order


def build_model(cfg, device, *, evaluation=False):
    model = AutoModelForCausalLM.from_pretrained(
        cfg["model_id"],
        trust_remote_code=False,
        dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
        attn_implementation="sdpa",
    )
    if model.config.model_type != cfg["model_type"]:
        raise ValueError("Unexpected backbone")
    spec = cfg["adapter"].copy()
    if evaluation:
        spec["pas_lambda"] = cfg["evaluation"]["pas_lambda"]
    names = inject_adapters(model, spec)
    if (
        len(names) != SHAPES[cfg["model_type"]][2] * 3
        or parameter_report(model)["trainable"] != cfg["expected_trainable_parameters"]
    ):
        raise ValueError("Unexpected number of projections or adapter parameters")
    model.to(device)
    model.config.use_cache = evaluation
    return model.train(not evaluation)


def load_tokenizer(cfg, manifest):
    tokenizer = AutoTokenizer.from_pretrained(cfg["model_id"], trust_remote_code=False)
    if (
        hashlib.sha256(tokenizer.chat_template.encode()).hexdigest()
        != manifest["chat_template_sha256"]
        or tokenizer.eos_token_id != manifest["eos_token_id"]
    ):
        raise ValueError("Tokenizer does not match the prepared data")
    return tokenizer


def train_epoch(model, rows, *, cfg, epoch, device, pad_id, optimizer, scheduler, log):
    t = cfg["training"]
    micro = t["micro_batch_size"]
    batch_size = micro * t["gradient_accumulation_steps"]
    order = epoch_order(len(rows), cfg["seed"], epoch)
    parameters = [p for p in model.parameters() if p.requires_grad]
    for offset in range(0, len(rows), batch_size):
        group = [rows[i] for i in order[offset : offset + batch_size]]
        # A final short microbatch has the same per-token weight as a full one.
        count = sum(r["response_tokens"] for r in group)
        optimizer.zero_grad(set_to_none=True)
        loss = 0.0
        lr = optimizer.param_groups[0]["lr"]
        for start in range(0, len(group), micro):
            batch = make_batch(group[start : start + micro], pad_id, device)
            with mixed_context(device):
                total, _ = causal_loss_sum(model, batch, t["loss_chunk_tokens"])
            (total / count).backward()
            loss += total.detach().item()
        norm = torch.nn.utils.clip_grad_norm_(
            parameters, t["max_grad_norm"], error_if_nonfinite=True
        )
        optimizer.step()
        scheduler.step()
        step = epoch * math.ceil(len(rows) / batch_size) + offset // batch_size + 1
        record = dict(
            step=step,
            epoch=epoch + 1,
            examples=len(group),
            supervised_tokens=count,
            task_ce=loss / count,
            learning_rate=lr,
            grad_norm_before_clip=norm.item(),
        )
        log.write(json.dumps(record) + "\n")
        if step == 1 or step % 5 == 0:
            print(record, flush=True)


def train(cfg, data, root):
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("The training recipes require a BF16-capable CUDA GPU")
    if root.exists() and any(root.iterdir()):
        raise FileExistsError(f"Training needs an empty directory: {root}")
    t = cfg["training"]
    manifest = check_data(cfg, data)
    rows = split_rows(cfg, data, "train")
    steps = math.ceil(len(rows) / (t["micro_batch_size"] * t["gradient_accumulation_steps"]))
    total_steps = steps * t["epochs"]
    seed_all(cfg["seed"])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda")
    load_tokenizer(cfg, manifest)
    model = build_model(cfg, device)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        params,
        lr=t["learning_rate"],
        betas=tuple(t["adam_betas"]),
        eps=t["adam_epsilon"],
        weight_decay=t["weight_decay"],
    )
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, math.ceil(total_steps * t["warmup_ratio"]), total_steps
    )
    root.mkdir(parents=True, exist_ok=True)
    write(root / "config.json", cfg)
    print({**parameter_report(model), "steps": total_steps}, flush=True)
    handle = activate_training_noise(model, t)
    try:
        with (root / "metrics.jsonl").open("x", encoding="utf-8", buffering=1) as log:
            for epoch in range(t["epochs"]):
                train_epoch(
                    model,
                    rows,
                    cfg=cfg,
                    epoch=epoch,
                    device=device,
                    pad_id=manifest["pad_token_id"],
                    optimizer=optimizer,
                    scheduler=scheduler,
                    log=log,
                )
                step = (epoch + 1) * steps
                path = root / f"checkpoint-{step:06d}"
                path.mkdir()
                save_adapter(model, path)
                write(path / "config.json", cfg)
                write(
                    path / "complete.json",
                    {
                        "step": step,
                        "config_sha256": digest(path / "config.json"),
                        "adapter_sha256": digest(path / "adapter.safetensors"),
                    },
                )
    finally:
        deactivate_training_noise(model, handle)
