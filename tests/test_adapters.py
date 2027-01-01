"""CPU checks for SpanLoRA. No pretrained weights are needed."""

import tempfile
import unittest

import torch
from torch import nn

from twinbasis.adapters import (
    SpanLoRALinear,
    adapter_state,
    inject_adapters,
    load_adapter,
    parameter_report,
    pas_logits,
    save_adapter,
)


class AdapterTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.spec = {
            "alpha": 16,
            "common_rank_by_target": {"q_proj": 3, "v_proj": 2},
            "private_rank": 1,
            "dropout": 0.05,
            "pas_lambda": 0.15,
            "pas_eps": 1e-6,
            "target_modules": ["q_proj", "v_proj"],
        }

    def test_injection_and_zero_initialization(self):
        model = nn.ModuleDict(
            {
                "q_proj": nn.Linear(10, 10, dtype=torch.bfloat16),
                "v_proj": nn.Linear(10, 4, dtype=torch.bfloat16),
                "o_proj": nn.Linear(10, 10, dtype=torch.bfloat16),
            }
        ).eval()
        x = torch.randn(2, 4, 10, dtype=torch.bfloat16)
        original = model["q_proj"](x)
        names = inject_adapters(model, self.spec)
        self.assertEqual(names, ["q_proj", "v_proj"])
        self.assertFalse(model["q_proj"].training)
        self.assertFalse(model["o_proj"].weight.requires_grad)
        self.assertTrue(torch.equal(original, model["q_proj"](x)))
        # r_c * (in + out) + r_p * (3 * in + out) + 4 * in
        self.assertEqual(parameter_report(model)["trainable"], 140 + 102)
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.assertEqual(param.dtype, torch.float32)
                self.assertNotIn("base.", name)
        with self.assertRaises(TypeError):
            inject_adapters(model, self.spec)

    def test_pas_detaches_energies(self):
        logits = torch.zeros(2, 4, requires_grad=True)
        h = [
            torch.full((2, rank), value, requires_grad=True)
            for rank, value in [(3, 2.0), (1, 2.0), (1, 4.0), (1, 0.0)]
        ]
        scores = pas_logits(logits, h, 0.15)
        self.assertTrue(torch.isfinite(scores).all())
        self.assertTrue(torch.equal(scores[:, 0], scores[:, 1]))
        self.assertTrue((scores[:, 2] > scores[:, 0]).all())
        self.assertIs(pas_logits(logits, h, 0.0), logits)
        scores.sum().backward()
        self.assertTrue(all(v.grad is None for v in h))
        self.assertTrue(torch.equal(logits.grad, torch.ones_like(logits)))

    def test_forward_matches_four_explicit_branches(self):
        layer = SpanLoRALinear(nn.Linear(10, 6), self.spec, "q_proj").eval()
        with torch.no_grad():
            layer.common_B.weight.normal_()
            layer.private_B.weight.normal_()
        x = torch.randn(2, 5, 10)
        activations = [layer.common_A(x)] + [a(x) for a in layer.private_A]
        bases = [layer.common_B] + [layer.private_B] * 3
        energy = torch.stack([h.square().mean(dim=-1) for h in activations], dim=-1)
        # The common normalization term cancels under softmax.
        logits = layer.lora_route(x) + 0.15 * (energy + 1e-6).log()
        weights = logits.softmax(dim=-1)
        expected = layer.base(x) + sum(
            weights[..., i : i + 1] * b(h) * (16 / h.shape[-1])
            for i, (b, h) in enumerate(zip(bases, activations))
        )
        actual = layer(x)
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
        actual.square().mean().backward()
        self.assertIsNone(layer.base.weight.grad)
        for p in layer.parameters():
            if p.requires_grad:
                self.assertIsNotNone(p.grad)
                self.assertTrue(torch.isfinite(p.grad).all())

    def test_adapter_round_trip_and_incompatible_rank(self):
        layer = SpanLoRALinear(nn.Linear(10, 6), self.spec, "q_proj").eval()
        with torch.no_grad():
            layer.common_B.weight.normal_()
            layer.private_B.weight.normal_()
        x = torch.randn(2, 10)
        expected = layer(x)
        with tempfile.TemporaryDirectory() as directory:
            save_adapter(layer, directory)
            layer.requires_grad_(False)
            layer.common_B.weight.zero_()
            layer.private_B.weight.zero_()
            load_adapter(layer, directory)
            self.assertTrue(torch.equal(layer(x), expected))
            self.assertEqual(len(adapter_state(layer)), 7)
            other = SpanLoRALinear(nn.Linear(10, 6), self.spec, "v_proj")
            with self.assertRaisesRegex(ValueError, "shape mismatch"):
                load_adapter(other, directory)

    def test_grouped_basis_round_trip(self):
        spec = {
            "alpha": 16,
            "basis_groups": [0, 0, 1, 1],
            "branch_ranks_by_target": {"q_proj": [2, 2, 2, 2]},
            "dropout": 0.05,
            "pas_lambda": 0.0,
            "pas_eps": 1e-6,
            "target_modules": ["q_proj"],
        }
        layer = SpanLoRALinear(nn.Linear(10, 6), spec, "q_proj").eval()
        with torch.no_grad():
            for basis in layer.basis_B:
                basis.weight.normal_()
        x = torch.randn(2, 10)
        expected = layer(x)
        self.assertEqual(parameter_report(layer)["trainable"], 4 * 2 * 10 + 2 * 2 * 6 + 4 * 10)
        with tempfile.TemporaryDirectory() as directory:
            save_adapter(layer, directory)
            with torch.no_grad():
                layer.basis_B[0].weight.zero_()
                layer.basis_B[1].weight.zero_()
            load_adapter(layer, directory)
            torch.testing.assert_close(layer(x), expected)
            self.assertEqual(len(adapter_state(layer)), 7)


if __name__ == "__main__":
    unittest.main()
