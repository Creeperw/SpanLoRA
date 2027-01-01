"""Exercise validation and test orchestration without GPUs or downloads."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from twinbasis import run
from twinbasis.config import adapter_tensor_count, digest, parameter_count, read, validate, write
from twinbasis.evaluate import verify_seeds

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


@pytest.mark.parametrize(
    "name,count,train_pas",
    [
        ("qwen15b_rank8", 1247232, 0.15),
        ("qwen15b_rank16", 2752512, 0.15),
        ("llama3b_rank8", 2580480, 0.15),
        ("llama3b_rank16", 5677056, 0.15),
    ],
)
def test_recipes(name, count, train_pas):
    cfg = validate(read(CONFIGS / f"{name}.json"))
    assert parameter_count(cfg) == count
    assert cfg["adapter"]["pas_lambda"] == train_pas
    assert cfg["evaluation"]["pas_lambda"] == 0.15
    assert (
        cfg["training"]["micro_batch_size"] == cfg["training"]["gradient_accumulation_steps"] == 8
    )
    cfg["adapter"]["private_rank"] += 1
    with pytest.raises(ValueError):
        validate(cfg)


@pytest.mark.parametrize(
    "name,count,tensors",
    [
        ("llama3b_rank16_core_3plus1_no_pas", 5677056, 7),
        ("llama3b_rank16_core_shared_pas", 5734400, 6),
        ("llama3b_rank16_core_shared_no_pas", 5734400, 6),
        ("qwen15b_rank16_shared4_pas_on", 2809856, 6),
        ("qwen15b_rank16_shared4_pas_off", 2809856, 6),
    ],
)
def test_grouped_ablation_recipes(name, count, tensors):
    path = CONFIGS / "ablations" / f"{name}.json"
    cfg = validate(read(path))
    assert parameter_count(cfg) == count
    assert adapter_tensor_count(cfg["adapter"]) == tensors


@pytest.mark.parametrize("seed", [65, 121])
def test_generation_seeds(seed):
    cfg = {"seed": seed, "evaluation": {"seed": 42}}
    engine = SimpleNamespace(model_config=SimpleNamespace(seed=42))
    params = SimpleNamespace(seed=42)
    assert verify_seeds(cfg, engine, params)["sampling_seed"] == 42
    params.seed = seed
    with pytest.raises(ValueError):
        verify_seeds(cfg, engine, params)
    params.seed = 42
    engine.model_config.seed = None
    with pytest.raises(ValueError):
        verify_seeds(cfg, engine, params)


def test_selection_and_cached_predictions(tmp_path, monkeypatch):
    cfg = validate(read(CONFIGS / "qwen15b_rank8.json"))
    cfg["seed"] = 65
    write(tmp_path / "config.json", cfg)
    for step in [403, 806, 1209]:
        path = tmp_path / f"checkpoint-{step:06d}"
        path.mkdir()
        write(path / "config.json", cfg)
        (path / "adapter.safetensors").write_bytes(str(step).encode())
        write(
            path / "complete.json",
            dict(
                step=step,
                config_sha256=digest(path / "config.json"),
                adapter_sha256=digest(path / "adapter.safetensors"),
            ),
        )
    calls = []

    def fake_generate(cmd, **kwargs):
        path = Path(cmd[cmd.index("--checkpoint") + 1])
        split = cmd[cmd.index("--split") + 1]
        pred = Path(cmd[cmd.index("--output") + 1])
        info = read(path / "complete.json")
        step = info["step"]
        calls.append((step, split))
        value = 5 if split == "test" else {403: 1, 806: 2, 1209: 2}[step]
        pred.write_text(json.dumps(dict(id=split, task_id="task861", response=str(value))))
        write(
            pred.with_suffix(".json"),
            dict(
                checkpoint=info,
                split=split,
                backend="vllm",
                predictions_sha256=digest(pred),
                engine_seed=42,
                sampling_seed=42,
                evaluation_seed=42,
            ),
        )
        report = dict(
            sha256=info["adapter_sha256"],
            config_sha256=info["config_sha256"],
            layers=28,
            sites=84,
            tensors=588,
            pas_lambda=0.15,
        )
        print("SPANLORA_LOADED " + json.dumps(report), file=kwargs["stdout"])

    monkeypatch.setattr(run.subprocess, "run", fake_generate)
    monkeypatch.setattr(run, "check_data", lambda *args: None)
    monkeypatch.setattr(run, "split_rows", lambda cfg, data, s: [dict(id=s, task_id="task861")])
    monkeypatch.setattr(
        run, "score", lambda rows: {"macro_primary_0_100": float(rows[0]["response"])}
    )
    for _ in range(2):
        run.select_and_test(tmp_path, tmp_path, "vllm")
    assert calls == [(403, "validation"), (806, "validation"), (1209, "validation"), (806, "test")]
    assert read(tmp_path / "result.vllm.json")["test_macro"] == 5
    path = tmp_path / "checkpoint-000806"
    report = path / "vllm" / "test.json"
    write(report, dict(read(report), engine_seed=65))
    with pytest.raises(ValueError, match="seed"):
        run.select_and_test(tmp_path, tmp_path, "vllm")
    (path / "adapter.safetensors").write_bytes(b"wrong checkpoint")
    with pytest.raises(ValueError, match="checkpoint"):
        run.select_and_test(tmp_path, tmp_path, "vllm")
