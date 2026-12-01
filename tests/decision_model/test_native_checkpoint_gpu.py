# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Opt-in smoke test against a user-supplied local Transformers decision checkpoint.

DECISION_CONFIG optionally sets one decision-config field (NAME=VALUE) for the second
case, for example a model-specific shared-state attention layout.
"""

import json
import os
import subprocess
import sys

import pytest
import torch


@pytest.mark.gpu
@pytest.mark.requires_model
@pytest.mark.parametrize(("method", "configured"), [("full", False), ("lora", True)])
def test_native_checkpoint_finetune_and_reload(tmp_path, method, configured):
    checkpoint = os.environ.get("DECISION_CHECKPOINT")
    if not checkpoint or not torch.cuda.is_available():
        pytest.skip("Set DECISION_CHECKPOINT and provide an NVIDIA GPU")
    world = min(2, torch.cuda.device_count())
    setting = os.environ.get("DECISION_CONFIG") if configured else None
    category = {
        "type": "choice",
        "instructions": "Choose the topic.",
        "criteria": {"billing": "Payment", "access": "Login"},
    }
    review = {"type": "noul", "instructions": "Does the payment need review?"}
    rows = []
    for index, state in enumerate(
        ["A payment was duplicated.", "A user cannot sign in.", "A card was charged twice."]
    ):
        questions = {"category": category}
        targets = {"category": "access" if index == 1 else "billing"}
        if index != 1:
            questions["review"] = review
            targets["review"] = True
        rows.append(
            {
                "id": str(index),
                "input": {"state": state, "questions": questions},
                "reference": {"targets": targets},
            }
        )
    train = tmp_path / "train.jsonl"
    validation = tmp_path / "validation.jsonl"
    train.write_text("".join(json.dumps(row) + "\n" for row in rows[:2]))
    validation.write_text(json.dumps(rows[2]) + "\n")
    run = tmp_path / "run"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            f"--nproc-per-node={world}",
            "--module",
            "scripts.decision_model.finetune_fsdp2",
            "--native-decision",
            "--checkpoint",
            checkpoint,
            "--train",
            str(train),
            "--eval",
            str(validation),
            "--method",
            method,
            "--batch",
            "2",
            "--max-steps",
            "1",
            "--no-save-best",
            "--output",
            str(run),
            *(["--decision-config", setting] if setting else []),
        ],
        check=True,
    )
    audit = json.loads((run / "runtime-audit.jsonl").read_text())
    assert audit["optimizer_steps"] == 1 and audit["max_abs_delta"] > 0
    exported = run / "last"
    prefix = [sys.executable, "-m"]
    shared = ["--native-decision", "--checkpoint", str(exported)]
    subprocess.run(
        [
            *prefix,
            "scripts.decision_model.validate_checkpoint",
            *shared,
            "--data",
            str(validation),
            "--method",
            method,
        ],
        check=True,
    )
    predictions = tmp_path / "evaluation"
    predictions.mkdir()
    # Keep inference inside the GPU allocation inherited from the caller.
    subprocess.run(
        [
            *prefix,
            "scripts.decision_model.evaluate",
            "--worker",
            *shared,
            "--input",
            str(validation),
            "--output-dir",
            str(predictions),
        ],
        check=True,
    )
    result = json.loads((predictions / "predictions.jsonl").read_text())
    assert result["id"] == rows[2]["id"]
    assert set(result["questions"]) == set(rows[2]["reference"]["targets"])
    metadata = json.loads((predictions / "summary.json").read_text())
    assert metadata["failures"] == 0
    receipt = json.loads((exported / "pure-pytorch-receipt.json").read_text())
    # The export saved the effective decision config; serving it reloads the same one.
    assert metadata["decision_config"] == receipt["decision_config"]
    if setting:
        name, value = setting.split("=", 1)
        saved = json.loads((exported / "decision.json").read_text())
        assert json.dumps(saved[name]) in (value, json.dumps(value))
