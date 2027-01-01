"""Exercise packed attention without requiring vLLM or a GPU."""

import sys
import unittest
from unittest.mock import Mock, patch

import torch
from torch import nn

from twinbasis import inference
from twinbasis.adapters import SpanLoRALinear, adapter_state
from twinbasis.config import TARGETS
from twinbasis.inference import (
    AdaptedQKV,
    InferenceAdapter,
    ReferenceRMSNorm,
    ReferenceRotary,
    ReferenceSiluAndMul,
)


class PackedLinear(nn.Linear):
    def forward(self, x):
        return super().forward(x), None


class InferenceTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.spec = {
            "common_rank_by_target": dict(zip(TARGETS, (7, 3, 3))),
            "private_rank": 3,
            "alpha": 32,
            "pas_lambda": 0.15,
            "dropout": 0.05,
            "target_modules": list(TARGETS),
        }

    @torch.no_grad()
    def test_packed_qkv_matches_separate_projections(self):
        sizes = (16, 4, 4)
        for bias in (True, False):
            with self.subTest(bias=bias):
                layers = nn.ModuleDict()
                for name, size in zip(TARGETS, sizes):
                    layer = SpanLoRALinear(nn.Linear(16, size, bias=bias), self.spec, name)
                    layer.common_B.weight.normal_()
                    layer.private_B.weight.normal_()
                    layers[name] = layer.eval()
                state = adapter_state(layers)
                packed = PackedLinear(16, sum(sizes), bias=bias)
                packed.weight.copy_(torch.cat([m.weight for m in layers.values()]))
                if bias:
                    packed.bias.copy_(torch.cat([m.bias for m in layers.values()]))
                adapters = [
                    InferenceAdapter(self.spec, state, name, "cpu", 16, size)
                    for name, size in zip(TARGETS, sizes)
                ]
                self.assertEqual(set().union(*(a.used_keys for a in adapters)), set(state))
                self.assertEqual(len(state), 21)
                self.assertEqual(adapters[0].common_scale, 32 / 7)
                self.assertEqual(adapters[0].private_scale, 32 / 3)
                module = AdaptedQKV(packed, adapters, sizes)
                x = torch.randn(11, 16)
                expected = torch.cat([m(x) for m in layers.values()], dim=-1)
                actual, deferred = module(x)
                self.assertIsNone(deferred)
                torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
                packed.to(dtype=torch.bfloat16)
                output, _ = module(x.bfloat16())
                self.assertEqual(output.dtype, torch.bfloat16)
                self.assertTrue(all(b.dtype == torch.float32 for b in module.buffers()))

    def test_malformed_checkpoint(self):
        layer = SpanLoRALinear(nn.Linear(16, 16), self.spec, "q_proj")
        state = adapter_state(nn.ModuleDict({"q_proj": layer}))
        with self.assertRaisesRegex(ValueError, "shape mismatch"):
            InferenceAdapter(self.spec, state, "q_proj", "cpu", 16, 4)
        state["q_proj.lora_route.weight"][0, 0] = torch.nan
        with self.assertRaisesRegex(ValueError, "finite FP32"):
            InferenceAdapter(self.spec, state, "q_proj", "cpu", 16, 16)

    def test_reference_operations(self):
        x = torch.randn(2, 8, dtype=torch.bfloat16)
        residual = torch.randn_like(x)
        weight = torch.randn(8, dtype=x.dtype)
        norm = ReferenceRMSNorm(weight, 1e-6)
        normalized, saved = norm(x, residual)
        self.assertTrue(torch.equal(saved, x + residual))
        self.assertTrue(torch.equal(normalized, norm(saved)))
        gate, up = x.chunk(2, dim=-1)
        torch.testing.assert_close(ReferenceSiluAndMul()(x), torch.nn.functional.silu(gate) * up)
        cos = torch.tensor([[1.0] * 4, [0.0] * 4], dtype=x.dtype)
        rotary = ReferenceRotary(cos, 1 - cos, 4)
        q, k = rotary(torch.tensor([1, 0]), x, x[:, :4])
        expected = x.clone()
        expected[0] = torch.cat([-x[0, 2:4], x[0, :2], -x[0, 6:], x[0, 4:6]])
        self.assertTrue(torch.equal(q, expected))
        self.assertTrue(torch.equal(k, expected[:, :4]))

    def test_lazy_registration(self):
        vllm = Mock()
        with patch.dict(sys.modules, {"vllm": vllm}), patch.object(inference, "_registered", False):
            inference.register()
            inference.register()
        register = vllm.ModelRegistry.register_model
        for arch in (
            "SpanLoRAQwen2ForCausalLM",
            "SpanLoRALlamaForCausalLM",
            "TwinBasisQwen2ForCausalLM",
            "TwinBasisLlamaForCausalLM",
        ):
            register.assert_any_call(arch, f"twinbasis.vllm_model:{arch}")
        self.assertEqual(register.call_count, 4)


if __name__ == "__main__":
    unittest.main()
