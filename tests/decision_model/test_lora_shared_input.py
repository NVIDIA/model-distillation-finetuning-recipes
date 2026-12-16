# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import copy

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from scripts.decision_model.finetune_fsdp2 import LoRALinear, lora_compute_weights
from scripts.decision_model.lora_shared_input import install_shared_input_lora


class Projections(nn.Module):
    def __init__(self, dtype=torch.bfloat16, dropout=0):
        super().__init__()
        for name, width, rank in (("first", 8, 4), ("second", 4, 3), ("third", 6, 2)):
            adapter = LoRALinear(nn.Linear(16, width, dtype=dtype), rank, rank * 2, dropout)
            with torch.no_grad():
                adapter.lora_B.normal_(0, 0.02)
            self.add_module(name, adapter)

    def forward(self, x, y, mode="shared"):
        if mode == "reordered":
            b = self.second(x)
            a = self.first(x)
        else:
            a = self.first(x)
            if mode == "abort":
                raise RuntimeError("interrupted")
            b = self.second(x if mode == "shared" else y)
        return a, b, self.third(y)


def test_shared_input_reuses_one_matmul_and_keeps_gradients_close(monkeypatch):
    torch.manual_seed(101)
    stock = Projections()
    fused = copy.deepcopy(stock)
    owners = install_shared_input_lora(fused, LoRALinear)
    assert len(owners) == 1
    assert stock.state_dict().keys() == fused.state_dict().keys()
    x = torch.randn(2, 5, 16, dtype=torch.bfloat16, requires_grad=True)
    y = x.detach().clone().requires_grad_()
    x_and_y = (x, y)
    widths = []
    original = F.linear

    def linear(inputs, weight, bias=None):
        widths.append(tuple(weight.shape))
        return original(inputs, weight, bias)

    monkeypatch.setattr(F, "linear", linear)
    for _ in range(2):  # Reset concatenated weights between optimizer steps.
        with (
            lora_compute_weights(tuple(stock.children())),
            lora_compute_weights(tuple(fused.children()), owners),
        ):
            stock(*x_and_y)
            fused(*x_and_y)
            for mode in ("shared", "distinct", "reordered", "shared"):
                eager = stock(*x_and_y, mode)
                widths.clear()
                candidate = fused(*x_and_y, mode)
                assert widths.count((7, 16)) == (mode != "reordered")
                assert len(widths) == (8 if mode == "shared" else 9)
                for actual, expected in zip(candidate, eager, strict=True):
                    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
                seeds = tuple(torch.randn_like(output) for output in eager)
                eager_grads, fused_grads = [
                    torch.autograd.grad(
                        outputs,
                        (*x_and_y, *(p for p in model.parameters() if p.requires_grad)),
                        seeds,
                    )
                    for model, outputs in ((stock, eager), (fused, candidate))
                ]
                for actual, expected in zip(fused_grads, eager_grads, strict=True):
                    if mode == "shared":
                        error = (actual.float() - expected.float()).norm()
                        assert error <= 0.02 * expected.float().norm() + 1e-8
                    else:
                        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
            with pytest.raises(RuntimeError, match="interrupted"):
                fused(*x_and_y, "abort")
            (group,) = owners[0].groups
            assert group.inputs is group.parts is None
            assert group.weight is not None
            for context in (torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16)):
                with context:
                    eager = stock(*x_and_y)
                    widths.clear()
                    candidate = fused(*x_and_y)
                    assert (7, 16) not in widths
                    for actual, expected in zip(candidate, eager, strict=True):
                        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        assert group.weight is group.inputs is group.parts is None


@pytest.mark.parametrize("dtype,dropout", [(torch.float32, 0), (torch.bfloat16, 0.1)])
def test_shared_input_leaves_ineligible_adapters_stock(dtype, dropout):
    model = Projections(dtype, dropout)
    assert not install_shared_input_lora(model, LoRALinear)
    assert all(child._shared_input is None for child in model.children())


def test_shared_input_does_not_fuse_aliases():
    model = Projections()
    model.alias = nn.Sequential(model.first)
    model.also_first = model.first
    assert install_shared_input_lora(model, LoRALinear)
    assert model.first._shared_input is None
    assert model.second._shared_input is not None


def test_shared_input_does_not_reuse_modified_tensor():
    class MutatingProjections(Projections):
        def forward(self, x, y, mode="shared"):
            a = self.first(x)
            if mode == "mutate":
                x.add_(1)
            return a, self.second(x), self.third(y)

    stock = MutatingProjections()
    fused = copy.deepcopy(stock)
    owners = install_shared_input_lora(fused, LoRALinear)
    x = torch.randn(2, 5, 16, dtype=torch.bfloat16)
    y = x.clone()
    with (
        lora_compute_weights(tuple(stock.children())),
        lora_compute_weights(tuple(fused.children()), owners),
    ):
        fused(x, y)
        assert len(owners[0].groups) == 1
        eager = stock(x.clone(), y, "mutate")
        candidate = fused(x.clone(), y, "mutate")
    for actual, expected in zip(candidate, eager, strict=True):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
