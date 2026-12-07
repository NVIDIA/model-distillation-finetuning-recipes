# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read option scores through the Transformers decision interface.

A decision model loads with ``AutoModelForDecision`` and carries a ``decision_config``
(``transformers.DecisionConfig`` or a model's own subclass). The recipe uses only that
interface, as ``DecisionMixin.decide`` does but with gradients::

    for inputs, questions in model.decision_config.prepare_inputs(request, tokenizer):
        scores = model(marks=..., num_options=..., question_type_ids=..., **inputs)

The model owns its prompt, option labels, readout, and attention, including how several
questions about one state share a read. Model-specific settings are decision-config
fields, set with ``--decision-config NAME=VALUE``. The Transformers decision API is
experimental and may change between releases.
"""

import dataclasses
import hashlib
import json
import random
import tempfile
from pathlib import Path

import torch
from torch import nn
from torch.utils._pytree import tree_map_only

from scripts.decision_model.runtime import example_length, question_supervision
from scripts.decision_model.targets import question_targets


def load_decision_model(checkpoint, *, native, **kwargs):
    if not native:
        from transformers import AutoModel

        return AutoModel.from_pretrained(checkpoint, **kwargs)
    try:
        from transformers import AutoModelForDecision
    except ImportError as error:
        raise ImportError(
            "--native-decision requires Transformers with AutoModelForDecision (5.24 or later)"
        ) from error
    return AutoModelForDecision.from_pretrained(checkpoint, **kwargs)


def parse_decision_config(settings):
    """NAME=VALUE strings to a mapping; values are JSON when they parse, else strings."""
    overrides = {}
    for setting in settings or []:
        name, separator, raw = setting.partition("=")
        if not separator or not name:
            raise ValueError(f"--decision-config expects NAME=VALUE, got {setting!r}")
        try:
            overrides[name] = json.loads(raw)
        except json.JSONDecodeError:
            overrides[name] = raw
    return overrides


def apply_decision_config(config, overrides):
    """Set decision-config fields; a name that is not a field of the config is an error."""
    if not overrides:
        return config
    names = {field.name for field in dataclasses.fields(config)}
    for name, value in overrides.items():
        if name not in names:
            raise ValueError(f"{type(config).__name__} has no setting {name!r}")
        try:
            setattr(config, name, value)
        except Exception as error:  # noqa: BLE001 -- strict dataclasses raise their own types
            raise ValueError(f"Invalid decision-config value {name}={value!r}: {error}") from error
    try:
        # Model-specific dataclasses can normalize and validate fields here.
        post_init = getattr(config, "__post_init__", None)
        if callable(post_init):
            post_init()
        validate = getattr(config, "validate", None)
        if callable(validate):
            validate()
    except Exception as error:  # noqa: BLE001
        raise ValueError(f"Invalid decision config: {error}") from error
    # Logits processors are cached from the temperature; rebuild them on next use.
    if "_logits_processors" in vars(config):
        config._logits_processors = None
    return config


def decision_config_record(config):
    """The effective decision config as save_pretrained writes it: class and SHA-256.

    Hashes decision.json and the template (newlines normalized), so the record of an
    export equals the record of its reloaded config whenever the reload is faithful.
    """
    digest = hashlib.sha256()
    with tempfile.TemporaryDirectory() as directory:
        config.save_pretrained(directory)
        for name in ("decision.json", "decision_template.jinja"):
            path = Path(directory) / name
            text = path.read_text(encoding="utf-8") if path.is_file() else ""
            digest.update(name.encode() + b"\0" + text.replace("\r\n", "\n").encode() + b"\0")
    return {"class": type(config).__name__, "sha256": digest.hexdigest()}


class NativeRows:
    def __init__(self, model, tokenizer, max_tokens):
        self.config = model.decision_config
        self.tokenizer = tokenizer
        self.max_tokens = max_tokens

    def __call__(self, row, shuffle_seed=None):
        payload = row["input"]
        questions = payload["questions"]
        targets = question_targets(row, questions)
        multi = "targets" in row["reference"]
        soft = row.get("soft_labels")
        if multi and soft is not None:
            raise ValueError("soft_labels apply only to one-question rows with reference.target")
        if shuffle_seed is not None:
            shuffled = dict(questions)
            rng = random.Random(shuffle_seed)
            for key, question in questions.items():
                if question.get("type") == "choice":
                    items = list(question["criteria"].items())
                    rng.shuffle(items)
                    shuffled[key] = dict(question, criteria=dict(items))
            payload = dict(payload, questions=shuffled)

        seen = set()
        reads, ordered = [], []
        for inputs, prepared in self.config.prepare_inputs(payload, self.tokenizer):
            group = []
            for q in prepared:
                if q.name not in targets or q.name in seen:
                    raise ValueError("Prepared question keys must match the input questions")
                seen.add(q.name)
                supervision = question_supervision(q.options, q.type, targets[q.name], soft)
                group.append(dict(supervision, key=q.name, type=q.type))
            ids = inputs["input_ids"]
            if not group or ids.ndim != 2 or ids.shape[0] != 1 or ids.shape[1] == 0:
                raise ValueError(
                    "Each prepared read must contain one sequence and at least one question"
                )
            if "marks" not in inputs:
                raise ValueError("prepare_inputs must give the marks that decide() reads")
            reads.append({"inputs": inputs, "questions": group, "decision_questions": prepared})
            ordered.extend(group)
        if not reads or seen != set(questions):
            raise ValueError("Prepared question keys must match the input questions")
        example = {"reads": reads, "questions": ordered, "multi": multi}
        return example if example_length(example) <= self.max_tokens else None


class NativeScorer(nn.Module):
    """Keep the same FSDP2/export parameter namespace as the prompt-module scorer."""

    def __init__(self, model):
        super().__init__()
        self.inner = model

    def forward(self, padded_decision_batch=None, **inputs):
        if padded_decision_batch is not None:
            if inputs:
                raise ValueError(
                    "A native decision batch cannot be combined with single-read inputs"
                )
            return self.inner.forward_padded_decision_batch(padded_decision_batch)
        return self.inner(**inputs)


def inputs_to_device(inputs, device):
    return tree_map_only(torch.Tensor, lambda tensor: tensor.to(device), dict(inputs))


def forward_inputs(read, device):
    """The keyword arguments decide() passes to the model's forward for one prepared read."""
    from transformers.decision.template_utils import Question

    inputs = inputs_to_device(read["inputs"], device)
    marks = inputs.pop("marks")
    questions = read["questions"]
    return {
        "marks": marks[None],
        "num_options": torch.tensor([[len(q["labels"]) for q in questions]], device=device),
        "question_type_ids": torch.tensor(
            [[Question.questions_types.index(q["type"]) for q in questions]], device=device
        ),
        **inputs,
    }


def read_scores(read, scorer, device):
    """Raw option scores of each question of one read: the model's differentiable forward."""
    scores = scorer(**forward_inputs(read, device))
    sizes = [len(q["labels"]) for q in read["questions"]]
    if not isinstance(scores, torch.Tensor) or scores.shape != (sum(sizes),):
        raise ValueError("Native decision forward must return one flat score per option")
    return scores.split(sizes)


def read_scores_batch(reads, scorer, device):
    """Raw option scores from a model-owned batch of otherwise model-specific reads."""
    totals = [sum(len(q["labels"]) for q in read["questions"]) for read in reads]
    scores = scorer(padded_decision_batch=[forward_inputs(read, device) for read in reads])
    if not isinstance(scores, torch.Tensor) or scores.shape != (sum(totals),):
        raise ValueError("Native decision batch must return one concatenated score tensor")
    result = []
    for read, values in zip(reads, scores.split(totals), strict=True):
        sizes = [len(q["labels"]) for q in read["questions"]]
        result.append(values.split(sizes))
    return result


def read_logits(read, scorer, device):
    """Training logits: raw scores in float32, before the decision config's processors."""
    return [values.float() for values in read_scores(read, scorer, device)]


def read_logits_batch(reads, scorer, device):
    """Training logits for a model-owned batch, before decision-config processors."""
    return [
        [values.float() for values in read_scores]
        for read_scores in read_scores_batch(reads, scorer, device)
    ]


def read_probabilities(read, scorer, config, device):
    """Serving probabilities: decide()'s logits processors (e.g. temperature), then softmax."""
    from transformers.decision.modeling_utils import process_scores

    inputs = read["inputs"]
    scores = [values.cpu() for values in read_scores(read, scorer, device)]
    processed = process_scores(
        config, inputs["input_ids"], inputs["marks"], read["decision_questions"], scores
    )
    return [values.softmax(-1) for values in processed]
