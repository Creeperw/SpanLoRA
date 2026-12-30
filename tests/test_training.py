"""Offline CPU training and generation on randomly initialized backbones."""

import io
import json
from copy import deepcopy
from pathlib import Path

import pytest
import torch
from transformers import (
    LlamaConfig,
    LlamaForCausalLM,
    Qwen2Config,
    Qwen2ForCausalLM,
    get_cosine_schedule_with_warmup,
)

from twinbasis.adapters import TwinBasisLinear, inject_adapters, load_adapter, save_adapter
from twinbasis.config import read
from twinbasis.train import activate_training_noise, deactivate_training_noise, train_epoch


@pytest.mark.parametrize(
    "recipe,config_cls,model_cls",
    [
        ("qwen15b_rank8", Qwen2Config, Qwen2ForCausalLM),
        ("llama3b_rank16", LlamaConfig, LlamaForCausalLM),
    ],
)
def test_train_and_generate(recipe, config_cls, model_cls, tmp_path):
    torch.manual_seed(42)
    cfg = read(Path(__file__).resolve().parents[1] / "configs" / f"{recipe}.json")
    cfg["seed"] = 42
    t = cfg["training"]
    t.update(micro_batch_size=2, gradient_accumulation_steps=2, loss_chunk_tokens=2)
    model = model_cls(
        config_cls(
            vocab_size=32,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=32,
            pad_token_id=0,
            bos_token_id=1,
            eos_token_id=2,
        )
    )
    fresh = deepcopy(model)
    model.train()
    assert len(inject_adapters(model, cfg["adapter"])) == 3
    # Two optimizer updates, the last with a single example. The first opens
    # the zero-initialized output factors so the second reaches the router.
    rows = []
    for i in range(5):
        response = [6 + i] * (1 + i % 2) + [2]
        rows.append(
            dict(
                input_ids=[1, 3 + i] + response,
                labels=[-100, -100] + response,
                response_tokens=len(response),
            )
        )
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=t["learning_rate"], weight_decay=t["weight_decay"])
    scheduler = get_cosine_schedule_with_warmup(optimizer, 0, 2)
    log = io.StringIO()
    handle = activate_training_noise(model, t)
    try:
        train_epoch(
            model,
            rows,
            cfg=cfg,
            epoch=0,
            device=torch.device("cpu"),
            pad_id=0,
            optimizer=optimizer,
            scheduler=scheduler,
            log=log,
        )
    finally:
        deactivate_training_noise(model, handle)
    steps = [json.loads(line) for line in log.getvalue().splitlines()]
    assert [s["examples"] for s in steps] == [4, 1]
    assert sum(s["supervised_tokens"] for s in steps) == 12
    assert all(p.grad is None for p in model.parameters() if not p.requires_grad)
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in params)
    assert model.model.layers[0].self_attn.v_proj.lora_route.weight.grad.abs().sum() > 0

    save_adapter(model, tmp_path)
    strength = cfg["evaluation"]["pas_lambda"]
    inject_adapters(fresh, dict(cfg["adapter"], pas_lambda=strength))
    load_adapter(fresh, tmp_path)
    for layer in model.modules():
        if isinstance(layer, TwinBasisLinear):
            layer.pas_lambda = strength
    prompt = torch.tensor([[1, 5]])
    with torch.no_grad():
        torch.testing.assert_close(fresh.eval()(prompt).logits, model.eval()(prompt).logits)
        tokens = fresh.generate(prompt, max_new_tokens=2, do_sample=False)
        assert 2 < tokens.shape[1] <= 4
        assert torch.equal(tokens, model.generate(prompt, max_new_tokens=2, do_sample=False))
