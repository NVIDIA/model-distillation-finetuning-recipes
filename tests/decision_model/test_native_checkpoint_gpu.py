# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Opt-in single-node GPU smoke tests using a local Transformers decision checkpoint.

Set DECISION_CHECKPOINT inside a GPU allocation. Select cases with ``pytest -k``:

* ``finetune_and_reload``: the original one-step FSDP2 tests (one or two GPUs).
  DECISION_CONFIG optionally overrides one decision-config field for LoRA.
* ``grouped_full_smoke``, ``ddp_lora_smoke``, ``grouped_full_resume``: two to
  four GPUs (DECISION_GPU_WORLD_SIZE, default 2). The checkpoint must prepare
  the two-question training row as two reads. DECISION_DISTRIBUTED_CONFIG can
  override one decision-config field (NAME=VALUE) for these three cases.
* ``prechange_dcp``: additionally set DECISION_PRECHANGE_SOURCE to a checkout
  before grouped FSDP2 support (e.g. a9c1445). Runs that trainer to create a
  real DCP in the test's temp directory, then resumes with current defaults.

DECISION_GPU_TIMEOUT_SECONDS overrides the per-process launch timeout (1800).
Allow space for a model export or a sharded model/optimizer checkpoint in basetemp.
"""

import json
import math
import os
import random
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import pytest
import torch

pytestmark = [pytest.mark.gpu, pytest.mark.requires_model, pytest.mark.distributed]

REPO = Path(__file__).resolve().parents[2]
TRAINER = "scripts.decision_model.finetune_fsdp2"
SEED = 101
SLOTS = 4
GROUPED = ("--fsdp-read-schedule", "grouped")


def _gpu_checkpoint():
    checkpoint = os.environ.get("DECISION_CHECKPOINT")
    if not checkpoint or not torch.cuda.is_available():
        pytest.skip("Set DECISION_CHECKPOINT and provide an NVIDIA GPU")
    path = Path(checkpoint).expanduser().resolve()
    assert path.is_dir(), f"DECISION_CHECKPOINT must be a local snapshot directory: {path}"
    return path


def _run(args, *, cwd=REPO):
    command = [sys.executable, "-m", *args]
    timeout = int(os.environ.get("DECISION_GPU_TIMEOUT_SECONDS", "1800"))
    assert timeout > 0, "DECISION_GPU_TIMEOUT_SECONDS must be positive"
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    with subprocess.Popen(command, cwd=cwd, env=env) as proc:
        try:
            code = proc.wait(timeout=timeout)
        except (KeyboardInterrupt, subprocess.TimeoutExpired):
            # Give torchrun's SIGTERM handler time to stop its rank workers.
            proc.terminate()
            try:
                proc.wait(timeout=40)
            except subprocess.TimeoutExpired:
                proc.kill()
            raise
        if code:
            raise subprocess.CalledProcessError(code, command)


def _row(index, state, *, multi=False):
    questions = {
        "category": {
            "type": "choice",
            "instructions": "Choose the topic.",
            "criteria": {"billing": "Payment", "access": "Login"},
        }
    }
    targets = {"category": "access" if index % 2 else "billing"}
    if multi:
        questions["review"] = {"type": "noul", "instructions": "Does the payment need review?"}
        targets["review"] = True
    return {
        "id": str(index),
        "input": {"state": state, "questions": questions},
        "reference": {"targets": targets},
    }


def _write_rows(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _train(
    checkpoint,
    train,
    validation,
    output,
    *,
    world,
    method,
    batch,
    per_device=1,
    steps=1,
    setting=None,
    options=(),
    observe=False,
    cwd=REPO,
):
    entry = (
        ["--run-path", str(Path(__file__).resolve()), str(output)]
        if observe
        else ["--module", TRAINER]
    )
    _run(
        [
            "torch.distributed.run",
            "--standalone",
            f"--nproc-per-node={world}",
            *entry,
            "--native-decision",
            "--checkpoint",
            str(checkpoint),
            "--train",
            str(train),
            "--eval",
            str(validation),
            "--method",
            method,
            "--batch",
            str(batch),
            "--per-device-batch-size",
            str(per_device),
            "--max-steps",
            str(steps),
            "--no-save-best",
            "--output",
            str(output),
            *(["--decision-config", setting] if setting else []),
            *options,
        ],
        cwd=cwd,
    )
    return output


def _assert_update(run, steps):
    (audit,) = _jsonl(run / "runtime-audit.jsonl")
    assert audit["optimizer_steps"] == steps
    assert math.isfinite(audit["max_abs_delta"]) and audit["max_abs_delta"] > 0
    return audit


def _assert_reload(exported, validation, row, method, setting=None):
    shared = ["--native-decision", "--checkpoint", str(exported)]
    _run(
        [
            "scripts.decision_model.validate_checkpoint",
            *shared,
            "--data",
            str(validation),
            "--method",
            method,
        ]
    )
    predictions = exported.parent / "evaluation"
    predictions.mkdir()
    _run(
        [
            "scripts.decision_model.evaluate",
            "--worker",
            *shared,
            "--input",
            str(validation),
            "--output-dir",
            str(predictions),
        ]
    )
    (result,) = _jsonl(predictions / "predictions.jsonl")
    assert result["id"] == row["id"]
    assert set(result["questions"]) == set(row["reference"]["targets"])
    metadata = _json(predictions / "summary.json")
    assert metadata["predicted_rows"] == 1 and metadata["failures"] == 0
    receipt = _json(exported / "pure-pytorch-receipt.json")
    assert metadata["decision_config"] == receipt["decision_config"]
    if setting:
        name, value = setting.split("=", 1)
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            pass
        assert _json(exported / "decision.json")[name] == value
    return receipt


@pytest.mark.parametrize(("method", "configured"), [("full", False), ("lora", True)])
def test_native_checkpoint_finetune_and_reload(tmp_path, method, configured):
    checkpoint = _gpu_checkpoint()
    setting = os.environ.get("DECISION_CONFIG") if configured else None
    validation_row = _row(2, "A card was charged twice.", multi=True)
    train = _write_rows(
        tmp_path / "train.jsonl",
        [_row(0, "A payment was duplicated.", multi=True), _row(1, "A user cannot sign in.")],
    )
    validation = _write_rows(tmp_path / "validation.jsonl", [validation_row])
    run = _train(
        checkpoint,
        train,
        validation,
        tmp_path / "run",
        world=min(2, torch.cuda.device_count()),
        method=method,
        batch=2,
        setting=setting,
    )
    _assert_update(run, 1)
    _assert_reload(run / "last", validation, validation_row, method, setting)


@dataclass(frozen=True)
class DistributedInputs:
    checkpoint: Path
    train: Path
    validation: Path
    validation_row: dict
    world: int

    @property
    def capacity(self):
        return SLOTS * self.world

    def run(self, output, method="full", options=(), *, observe=True, setting=None, cwd=REPO):
        return _train(
            self.checkpoint,
            self.train,
            self.validation,
            output,
            world=self.world,
            method=method,
            batch=2 * self.capacity,
            per_device=SLOTS,
            steps=2,
            setting=setting,
            observe=observe,
            cwd=cwd,
            options=(
                "--seed",
                str(SEED),
                "--skip-initial-eval",
                "--canonical-fraction",
                "1",
                *options,
            ),
        )


@pytest.fixture
def distributed_inputs(tmp_path):
    checkpoint = _gpu_checkpoint()
    requested = os.environ.get("DECISION_GPU_WORLD_SIZE")
    world = int(requested) if requested else 2
    assert 2 <= world <= 4, "DECISION_GPU_WORLD_SIZE must be between 2 and 4"
    if torch.cuda.device_count() < world:
        message = f"This distributed smoke needs {world} visible NVIDIA GPUs"
        if requested:
            pytest.fail(message)
        pytest.skip(message)

    capacity = SLOTS * world
    # The first step is full; the second has a full microstep then one real row.
    # Put the only multi-question row in the first step's final microstep.
    order = list(range(3 * capacity + 1))
    random.Random(SEED).shuffle(order)
    rows = [
        _row(
            index,
            ("A user cannot sign in. " if index % 2 else "A payment was duplicated. ")
            * (1 + index % 5),
            multi=index == order[capacity],
        )
        for index in range(len(order))
    ]
    validation_row = _row(len(rows) + 1, "A card was charged twice.", multi=True)
    train = _write_rows(tmp_path / "train.jsonl", rows)
    validation = _write_rows(tmp_path / "validation.jsonl", [validation_row])
    return DistributedInputs(checkpoint, train, validation, validation_row, world)


def _assert_segment(case, run, start, end, *, implementation, grouped=False):
    config = _json(run / "config.json")
    assert config["world_size"] == case.world
    assert config["gradient_accumulation_steps"] == 2
    assert config["usable_train_rows"] == 3 * case.capacity + 1
    assert config["implementation"] == implementation
    assert config["fsdp_read_schedule"] == ("grouped" if grouped else "legacy")
    assert config["no_grad_checkpointing"] is (grouped or implementation == "ddp")
    assert (config["start_step"], config["job_stop_step"], config["total_steps"]) == (
        start,
        end,
        2,
    )
    segment = _json(run / "segment.json")
    assert (segment["start_step"], segment["completed_step"], segment["complete"]) == (
        start,
        end,
        end == 2,
    )
    assert (run / "SUCCESS").is_file() == (end == 2)
    records = _jsonl(run / "training.jsonl")
    assert [record["step"] for record in records] == list(range(start + 1, end + 1))
    for record in records:
        assert record["epoch"] == 1
        assert all(math.isfinite(record[key]) for key in ("loss", "grad_norm", "lr"))
        assert record["loss"] >= 0 and record["grad_norm"] >= 0 and record["lr"] > 0
    audit = _assert_update(run, end)
    for key in ("fsdp2_units", "sharded_parameter_tensors"):
        assert config[key] == audit[key]
        assert (audit[key] > 0) == (implementation == "fsdp2")
    if end == 2:
        (validation,) = _jsonl(run / "validation.jsonl")
        assert (validation["step"], validation["rows"], validation["questions"]) == (2, 1, 2)
        assert 0 <= validation["accuracy"] <= 1 and math.isfinite(validation["cross_entropy"])
    return config, records, audit


def _assert_rank_coverage(case, run, start, end, *, grouped=False):
    ranks = [_json(run / f"test-rank-{rank}.json") for rank in range(case.world)]
    microsteps = [rank["microsteps"] for rank in ranks]
    assert [len(items) for items in microsteps] == [2 * (end - start)] * case.world
    for index, calls in enumerate(zip(*microsteps, strict=True), start=2 * start):
        assert all(call["synchronize"] == (index % 2 == 1) for call in calls)
        assert all(call["reads_per_backward"] == (4 if grouped else 1) for call in calls)
        assert [call["valid_rows"] for call in calls] == (
            [1] + [0] * (case.world - 1) if index == 3 else [SLOTS] * case.world
        )
        counts = sorted(call["reads"] for call in calls)
        if index == 1:
            assert counts == [SLOTS] * (case.world - 1) + [SLOTS + 1], (
                f"Expected 4 vs 5 prepared reads, got {counts}. Use a checkpoint or "
                "DECISION_DISTRIBUTED_CONFIG that prepares the two training questions separately."
            )
        else:
            assert counts == [SLOTS] * case.world
    return ranks


def test_native_checkpoint_grouped_full_smoke(tmp_path, distributed_inputs):
    case = distributed_inputs
    setting = os.environ.get("DECISION_DISTRIBUTED_CONFIG")
    run = case.run(tmp_path / "grouped", options=GROUPED, setting=setting)
    _assert_segment(case, run, 0, 2, implementation="fsdp2", grouped=True)
    _assert_rank_coverage(case, run, 0, 2, grouped=True)
    receipt = _assert_reload(run / "last", case.validation, case.validation_row, "full", setting)
    assert receipt["fsdp2"] is True
    assert receipt["state_dict_implementation"] == "layer-first-fsdp2"


def test_native_checkpoint_ddp_lora_smoke(tmp_path, distributed_inputs):
    case = distributed_inputs
    setting = os.environ.get("DECISION_DISTRIBUTED_CONFIG")
    run = case.run(tmp_path / "ddp", "lora", ("--lora-backend", "ddp"), setting=setting)
    config, _, audit = _assert_segment(case, run, 0, 2, implementation="ddp")
    assert config["lora_balance_by_length"] is True
    assert audit["audited_parameter"].endswith(".lora_B")
    ranks = _assert_rank_coverage(case, run, 0, 2)
    assert all(rank["end_sample"] == ranks[0]["end_sample"] for rank in ranks)
    receipt = _assert_reload(run / "last", case.validation, case.validation_row, "lora", setting)
    assert receipt["native_decision"] is True and receipt["fsdp2"] is False
    assert receipt["state_dict_implementation"] == "replicated-ddp-rank-zero"


def test_native_checkpoint_grouped_full_resume(tmp_path, distributed_inputs):
    case = distributed_inputs
    setting = os.environ.get("DECISION_DISTRIBUTED_CONFIG")
    # Probe FP32 parameters rather than writing two full BF16 exports (which also
    # round away small changes). Only the paused arm writes a DCP.
    options = (*GROUPED, "--lr", "1e-5", "--no-save-last")
    uninterrupted = case.run(tmp_path / "uninterrupted", options=options, setting=setting)
    _, continuous, continuous_audit = _assert_segment(
        case, uninterrupted, 0, 2, implementation="fsdp2", grouped=True
    )
    full_ranks = _assert_rank_coverage(case, uninterrupted, 0, 2, grouped=True)

    dcp = tmp_path / "dcp"
    paused = case.run(
        tmp_path / "paused",
        options=(*options, "--stop-step", "1", "--save-dcp", str(dcp)),
        setting=setting,
    )
    _, first, first_audit = _assert_segment(
        case, paused, 0, 1, implementation="fsdp2", grouped=True
    )
    first_ranks = _assert_rank_coverage(case, paused, 0, 1, grouped=True)
    resumed = case.run(
        tmp_path / "resumed",
        options=(*options, "--resume", str(dcp / "step_1")),
        setting=setting,
    )
    _, second, second_audit = _assert_segment(
        case, resumed, 1, 2, implementation="fsdp2", grouped=True
    )
    second_ranks = _assert_rank_coverage(case, resumed, 1, 2, grouped=True)
    assert continuous_audit["audited_parameter"] == first_audit["audited_parameter"]
    assert continuous_audit["audited_parameter"] == second_audit["audited_parameter"]
    for expected, actual in zip(continuous, first + second, strict=True):
        assert actual["lr"] == expected["lr"]
        assert actual["loss"] == pytest.approx(expected["loss"], abs=0.005)
        assert actual["grad_norm"] == pytest.approx(expected["grad_norm"], rel=0.02, abs=0.001)
    (expected_val,) = _jsonl(uninterrupted / "validation.jsonl")
    (resumed_val,) = _jsonl(resumed / "validation.jsonl")
    assert resumed_val["cross_entropy"] == pytest.approx(expected_val["cross_entropy"], abs=0.005)
    for full, before, after in zip(full_ranks, first_ranks, second_ranks, strict=True):
        assert after["start_sample"] == before["end_sample"]
        assert after["end_sample"] == pytest.approx(full["end_sample"], rel=0, abs=5e-7)


def test_native_checkpoint_prechange_dcp(tmp_path, distributed_inputs):
    source = os.environ.get("DECISION_PRECHANGE_SOURCE")
    if not source:
        pytest.skip("Set DECISION_PRECHANGE_SOURCE to a checkout of the pre-change trainer")
    source = Path(source).expanduser().resolve()
    assert source != REPO and (source / "scripts/decision_model/finetune_fsdp2.py").is_file()
    case = distributed_inputs
    dcp = tmp_path / "prechange-dcp"
    original = case.run(
        tmp_path / "prechange",
        options=("--stop-step", "1", "--save-dcp", str(dcp)),
        observe=False,
        cwd=source,
    )
    assert "fsdp_read_schedule" not in _json(original / "config.json"), (
        "DECISION_PRECHANGE_SOURCE must predate the grouped FSDP2 trainer"
    )
    checkpoint = dcp / "step_1"
    metadata = _json(checkpoint / "decision-training-state.json")
    assert metadata["step"] == 1
    assert "fsdp_read_schedule" not in metadata["signature"]["settings"]
    resumed = case.run(
        tmp_path / "resumed-legacy",
        options=("--resume", str(checkpoint), "--no-save-last"),
        observe=False,
    )
    config, _, _ = _assert_segment(case, resumed, 1, 2, implementation="fsdp2")
    assert config["resume_signature"] == metadata["signature"]


def _parameter_sample(tensor):
    values = tensor.detach().reshape(-1)
    stride = max(1, math.ceil(values.numel() / 1024))
    return values[::stride].float().cpu().tolist()


def _observed_train(output, argv):
    """Torchrun entry point: record real rank-local inputs without changing training."""
    from scripts.decision_model import finetune_fsdp2 as trainer

    trace = {"microsteps": []}
    native_backward = trainer.native_backward
    audited_parameter_delta = trainer.audited_parameter_delta

    def observe_backward(
        examples, valid, scorer, device, world, valid_count, kl_weight, synchronize, **kwargs
    ):
        trace["microsteps"].append(
            {
                "reads": sum(len(example["reads"]) for example in examples),
                "valid_rows": sum(valid),
                "synchronize": synchronize,
                "reads_per_backward": kwargs.get("reads_per_backward", 1),
            }
        )
        return native_backward(
            examples, valid, scorer, device, world, valid_count, kl_weight, synchronize, **kwargs
        )

    def observe_delta(parameter, baseline, device):
        delta = audited_parameter_delta(parameter, baseline, device)
        local = parameter.to_local() if hasattr(parameter, "to_local") else parameter
        trace["start_sample"] = _parameter_sample(baseline)
        trace["end_sample"] = _parameter_sample(local)
        return delta

    trainer.native_backward = observe_backward
    trainer.audited_parameter_delta = observe_delta
    trainer.main(argv)
    (Path(output) / f"test-rank-{os.environ['RANK']}.json").write_text(
        json.dumps(trace, allow_nan=False), encoding="utf-8"
    )


if __name__ == "__main__":
    _observed_train(sys.argv[1], sys.argv[2:])
