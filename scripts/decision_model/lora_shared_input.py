# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Share the first LoRA matmul for sibling projections with the same input."""

from collections import Counter
from functools import partial

import torch
from torch import nn
from torch.nn import functional as F


def _eligible(inputs, a):
    return (
        type(inputs) is torch.Tensor
        and inputs.layout == torch.strided
        and inputs.device == a.device
        and inputs.dtype == a.dtype
        and inputs.ndim > 0
        and inputs.shape[-1] == a.shape[-1]
        and not inputs.is_inference()
        and torch.is_grad_enabled()
        and not torch.is_autocast_enabled(inputs.device.type)
    )


class _SharedInput:
    def __init__(self, members):
        self.members = members
        self.ranks = [member.rank for member in members]
        self.weight = None
        self.reset_read()

    def reset_read(self):
        self.blocked = False
        self.clear_parts()

    def clear_parts(self):
        self.inputs = self.parts = None
        self.next_index = 0
        self.version = None
        self.requires_grad = False

    def project(self, owner, index, inputs, a):
        if owner.depth != 1 or self.blocked:
            return None
        if (
            not _eligible(inputs, a)
            or index != self.next_index
            or (
                index != 0
                and (
                    inputs is not self.inputs
                    or inputs._version != self.version
                    or inputs.requires_grad != self.requires_grad
                )
            )
        ):
            self.blocked = True
            self.clear_parts()
            return None
        if index == 0:
            if self.weight is None:
                self.weight = torch.cat([member._compute_weights[0] for member in self.members])
            # Concatenation saves no tensors for backward and is reused per step.
            # The activation and its graph are only reused within one parent call.
            self.parts = F.linear(inputs, self.weight).split(self.ranks, dim=-1)
            self.inputs = inputs
            self.version = inputs._version
            self.requires_grad = inputs.requires_grad
        result = self.parts[index]
        self.next_index = index + 1
        if self.next_index == len(self.members):
            self.clear_parts()
        return result


class _Siblings:
    def __init__(self, parent, members):
        self.members = members
        self.depth = 0
        self.active = False
        self.pending = []
        self.discovered = False
        self.groups = []
        parent.register_forward_pre_hook(self.begin)
        parent.register_forward_hook(self.end, always_call=True)
        for member in members:
            member._shared_input = partial(self.observe, member)

    def begin(self, parent, args):
        if self.active:
            self.depth += 1
            if self.depth == 2:
                # A reentrant parent call makes the outer discovery ambiguous.
                self.pending.clear()
                for group in self.groups:
                    group.reset_read()

    def observe(self, member, inputs, a):
        if self.depth == 1 and _eligible(inputs, a):
            self.pending.append((member, inputs, inputs._version, inputs.requires_grad))

    def end(self, parent, args, output):
        if not self.depth:
            return
        self.depth -= 1
        if self.depth:
            return
        if not self.discovered and self.pending and output is not None:
            self.discover()
        self.pending.clear()
        for group in self.groups:
            group.reset_read()

    def discover(self):
        counts = Counter(member for member, *_ in self.pending)
        by_input = {}
        for member, inputs, version, requires_grad in self.pending:
            if counts[member] == 1:
                by_input.setdefault((id(inputs), version, requires_grad), []).append(member)
        for member in self.members:
            member._shared_input = None
        for members in by_input.values():
            if len(members) > 1:
                group = _SharedInput(members)
                self.groups.append(group)
                for index, member in enumerate(members):
                    member._shared_input = partial(group.project, self, index)
        self.discovered = True

    def reset_step(self):
        self.active = False
        self.depth = 0
        self.pending.clear()
        for group in self.groups:
            group.weight = None
            group.reset_read()


def install_shared_input_lora(model, adapter_type):
    """Register only unaliased, dropout-free BF16 linear adapters."""
    parents = tuple(model.modules())
    # children() collapses aliases, so count registrations before grouping.
    uses = Counter(child for parent in parents for child in parent._modules.values())
    owners = []
    for parent in parents:
        members = [
            child
            for child in parent.children()
            if type(child) is adapter_type
            and uses[child] == 1
            and type(child.dropout) is nn.Identity
            and type(child.base) is nn.Linear
            and child.base.weight.dtype == torch.bfloat16
        ]
        if len(members) > 1:
            owners.append(_Siblings(parent, members))
    return tuple(owners)
