"""Single-device, unquantized SpanLoRA vLLM workers."""

import hashlib
import json
from pathlib import Path

import torch
from safetensors.torch import load_file
from vllm.model_executor.models.llama import LlamaForCausalLM
from vllm.model_executor.models.qwen2 import Qwen2ForCausalLM

from .config import TARGETS
from .inference import (
    AdaptedQKV,
    InferenceAdapter,
    ReferenceRMSNorm,
    ReferenceRotary,
    ReferenceSiluAndMul,
)


class _SpanLoRAWorker:
    def __init__(self, *, vllm_config, prefix=""):
        parallel = vllm_config.parallel_config
        if parallel.tensor_parallel_size != 1 or parallel.pipeline_parallel_size != 1:
            raise ValueError("SpanLoRA requires a single vLLM device")
        if vllm_config.quant_config is not None:
            raise ValueError("SpanLoRA requires an unquantized backbone")
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        if self.config.model_type != self.backbone_type:
            raise ValueError("The vLLM worker and model type do not match")
        checkpoint = getattr(self.config, "spanlora_checkpoint", None)
        if checkpoint is None:
            checkpoint = self.config.twinbasis_checkpoint
        expected_hash = getattr(self.config, "spanlora_sha256", None)
        if expected_hash is None:
            expected_hash = self.config.twinbasis_sha256
        self.checkpoint = Path(checkpoint)
        self.expected_hash = expected_hash
        self.max_length = vllm_config.model_config.max_model_len

    def _reference_rotary(self):
        if self.backbone_type == "llama":
            from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding

            embedding = LlamaRotaryEmbedding
        else:
            from transformers.models.qwen2.modeling_qwen2 import Qwen2RotaryEmbedding

            embedding = Qwen2RotaryEmbedding
        attention = self.model.layers[0].self_attn
        device = attention.qkv_proj.weight.device
        rope = embedding(config=self.config, device=device)
        x = torch.empty((1, 1, self.config.hidden_size), device=device, dtype=torch.bfloat16)
        positions = torch.arange(self.max_length, device=device).unsqueeze(0)
        cos, sin = rope(x, positions)
        return ReferenceRotary(cos[0], sin[0], attention.head_dim)

    @torch.no_grad()
    def load_weights(self, weights):
        loaded = super().load_weights(weights)
        path = self.checkpoint / "adapter.safetensors"
        if hashlib.sha256(path.read_bytes()).hexdigest() != self.expected_hash:
            raise ValueError("Adapter changed after checkpoint selection")
        config_bytes = (self.checkpoint / "config.json").read_bytes()
        cfg = json.loads(config_bytes)
        spec = dict(cfg["adapter"], pas_lambda=cfg["evaluation"]["pas_lambda"])
        if set(spec["target_modules"]) != set(TARGETS):
            raise ValueError("The vLLM worker requires Q, K and V adapters")
        state = load_file(str(path), device="cpu")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")

        # Match the BF16 rounding points of the original serving code.
        rotary = self._reference_rotary()
        eps = self.config.rms_norm_eps
        consumed = set()
        runtime_pas = set()
        for i, layer in enumerate(self.model.layers):
            layer.input_layernorm = ReferenceRMSNorm(layer.input_layernorm.weight, eps)
            layer.post_attention_layernorm = ReferenceRMSNorm(
                layer.post_attention_layernorm.weight, eps
            )
            layer.mlp.act_fn = ReferenceSiluAndMul()
            attention = layer.self_attn
            attention.rotary_emb = rotary
            base = attention.qkv_proj
            if self.backbone_type == "llama" and base.bias is not None:
                raise ValueError("Expected bias-free Llama attention")
            sizes = (attention.q_size, attention.kv_size, attention.kv_size)
            adapters = []
            for name, size in zip(TARGETS, sizes):
                prefix = f"model.layers.{i}.self_attn.{name}"
                adapter = InferenceAdapter(
                    spec,
                    state,
                    prefix,
                    base.weight.device,
                    expected_in=self.config.hidden_size,
                    expected_out=size,
                )
                consumed.update(adapter.used_keys)
                runtime_pas.add(adapter.pas_lambda)
                adapters.append(adapter)
            attention.qkv_proj = AdaptedQKV(base, adapters, sizes)
        self.model.norm = ReferenceRMSNorm(self.model.norm.weight, eps)
        if consumed != set(state):
            raise ValueError(f"Unconsumed adapter weights: {set(state) - consumed}")
        if runtime_pas != {cfg["evaluation"]["pas_lambda"]}:
            raise ValueError("Mounted PAS coefficients disagree with the evaluation settings")
        layers = len(self.model.layers)
        report = {
            "sha256": self.expected_hash,
            "config_sha256": hashlib.sha256(config_bytes).hexdigest(),
            "layers": layers,
            "sites": len(TARGETS) * layers,
            "tensors": len(consumed),
            "pas_lambda": runtime_pas.pop(),
        }
        print("SPANLORA_LOADED " + json.dumps(report, sort_keys=True), flush=True)
        return {name.replace(".qkv_proj.", ".qkv_proj.base.") for name in loaded}


class SpanLoRAQwen2ForCausalLM(_SpanLoRAWorker, Qwen2ForCausalLM):
    backbone_type = "qwen2"


class SpanLoRALlamaForCausalLM(_SpanLoRAWorker, LlamaForCausalLM):
    backbone_type = "llama"


# Keep old architecture names loadable for previously produced checkpoints.
TwinBasisQwen2ForCausalLM = SpanLoRAQwen2ForCausalLM
TwinBasisLlamaForCausalLM = SpanLoRALlamaForCausalLM
