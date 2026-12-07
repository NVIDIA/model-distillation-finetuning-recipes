# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from copy import deepcopy
from dataclasses import dataclass
from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn

pytest.importorskip("transformers.decision")

from transformers.decision.configuration_utils import (  # noqa: E402
    DecisionConfig as TransformersDecisionConfig,
)
from transformers.decision.modeling_utils import DecisionMixin  # noqa: E402
from transformers.decision.template_utils import Question  # noqa: E402

from scripts.decision_model import finetune_fsdp2 as training  # noqa: E402
from scripts.decision_model.evaluate import predict_row  # noqa: E402
from scripts.decision_model.native import (  # noqa: E402
    NativeRows,
    NativeScorer,
    apply_decision_config,
    decision_config_record,
    parse_decision_config,
    read_logits,
    read_logits_batch,
)
from scripts.decision_model.score import score_questions  # noqa: E402
from scripts.decision_model.split_packed import row_labels  # noqa: E402
from scripts.decision_model.validate_checkpoint import validate_native_row  # noqa: E402


@dataclass
class DecisionConfig(TransformersDecisionConfig):
    """Prepares one read per question, or one shared read with state_sees_no_questions."""

    decision_attention_layout: str = "state_sees_paired_question"

    def prepare_inputs(self, request, tokenizer):
        assert set(request) == {"state", "questions", "assets"}
        questions = []
        for key, raw in reversed(request["questions"].items()):
            if raw["type"] == "score":
                options = [str(i) for i in range(len(raw["criteria"]))]
            elif raw["type"] == "noul":
                options = ["false", "true"]
            else:
                options = list(raw["criteria"])
            questions.append(
                Question(
                    name=key,
                    type=raw["type"],
                    instructions=raw.get("instructions"),
                    options=options,
                    labels=list("ABC")[: len(options)],
                    descriptions=[],
                )
            )
        groups = (
            [questions]
            if self.decision_attention_layout == "state_sees_no_questions"
            else [[q] for q in questions]
        )
        for group in groups:
            sizes = [len(q.options) for q in group]
            ids = torch.tensor([[*range(sum(sizes))]])
            marks = torch.tensor(sizes).cumsum(0)
            yield {"input_ids": ids, "marks": marks}, group


class DecisionModel(DecisionMixin, nn.Module):
    """Standard decision forward: one flat score per option of each marked question."""

    def __init__(self):
        nn.Module.__init__(self)
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(12, 4)
        block = nn.Module()
        block.q_proj = nn.Linear(4, 4)
        self.model.layers = nn.ModuleList([block])
        self.model.norm = nn.LayerNorm(4)
        self.lm_head = nn.Linear(4, 1)
        self.decision_config = DecisionConfig()
        self.batch_calls = 0

    @property
    def device(self):
        return self.lm_head.weight.device

    def forward(self, input_ids, marks, num_options, question_type_ids):
        assert marks.ndim == num_options.ndim == question_type_ids.ndim == 2
        assert input_ids.numel() == int(num_options.sum()) == int(marks[0, -1])
        x = self.model.embed_tokens(input_ids)
        x = self.model.layers[0].q_proj(x)
        return self.lm_head(self.model.norm(x)).flatten()

    def forward_padded_decision_batch(self, batch):
        self.batch_calls += 1
        return torch.cat([self(**inputs) for inputs in batch])


def sample():
    return {
        "id": "sample",
        "input": {
            "state": "A parcel arrived.",
            "assets": {},
            "questions": {
                "category": {
                    "type": "choice",
                    "criteria": {"local": "a", "regional": "b", "other": "c"},
                },
                "priority": {"type": "score", "criteria": ["low", "high"]},
                "delivered": {"type": "noul"},
            },
        },
        "reference": {"targets": {"category": "regional", "priority": 1, "delivered": True}},
    }


def single_sample():
    row = sample()
    row["input"]["questions"] = {"category": row["input"]["questions"]["category"]}
    row["reference"] = {"target": "regional"}
    row["soft_labels"] = {"other": 6, "regional": 2}
    return row


@pytest.mark.parametrize("packed", [False, True])
def test_native_semantic_options_and_predictions(packed):
    model = DecisionModel()
    row = sample()
    original = deepcopy(row)
    if packed:
        apply_decision_config(
            model.decision_config, {"decision_attention_layout": "state_sees_no_questions"}
        )
    prepare = NativeRows(model, object(), 7)
    example = prepare(row)
    assert len(example["reads"]) == (1 if packed else 3)
    assert training.example_length(example) == (7 if packed else 3)
    assert [(q["key"], q["labels"][q["gold"]]) for q in example["questions"]] == [
        ("delivered", "true"),
        ("priority", "1"),
        ("category", "regional"),
    ]
    shorter = NativeRows(model, object(), training.example_length(example) - 1)
    assert shorter(row) is None
    question = prepare(single_sample(), shuffle_seed=1)["questions"][0]
    assert question["labels"] != ["local", "regional", "other"]
    assert dict(zip(question["labels"], question["soft"])) == {
        "other": 0.75,
        "regional": 0.25,
        "local": 0,
    }
    shuffled = prepare(row, shuffle_seed=1)
    assert shuffled["questions"][1]["labels"] == ["0", "1"]
    assert row == original
    model.decision_config.temperature = {"choice": 2.0, "score": 0.5}
    with torch.no_grad():
        prediction = predict_row("sample", example, model, mask_id=None, device="cpu")
        # Evaluation matches serving: decide(), with the decision config's temperatures.
        for inputs, questions in model.decision_config.prepare_inputs(row["input"], None):
            served = model.decide(**inputs, decision_questions=questions)
            for q, values in zip(questions, served, strict=True):
                expected = dict(zip(q.options, values.softmax(-1).tolist()))
                assert prediction["questions"][q.name]["probs"] == pytest.approx(expected)
    assert score_questions([row], {"sample": prediction})["scored_questions"] == 3
    assert set(row_labels(row)) == {
        ("delivered", "true"),
        ("priority", "1"),
        ("category", "regional"),
    }
    result = validate_native_row(
        model,
        object(),
        row,
        SimpleNamespace(max_tokens=20, atol=0, rtol=0),
        "cpu",
    )
    assert all(q["max_logit_difference"] == 0 for q in result.values())


def test_native_rejects_missing_questions_and_wrong_score_shape():
    model = DecisionModel()
    row = sample()
    reads = list(model.decision_config.prepare_inputs(row["input"], None))
    prepare = NativeRows(model, None, 20)
    for invalid in (reads[:-1], reads + reads[:1]):
        model.decision_config.prepare_inputs = lambda *_, result=invalid: result
        with pytest.raises(ValueError, match="question keys"):
            prepare(row)
    read = {"inputs": reads[0][0], "questions": [{"labels": ["no", "yes"], "type": "noul"}]}
    for scores in (torch.ones(1, 2), torch.ones(3)):
        with pytest.raises(ValueError, match="flat score"):
            read_logits(read, lambda result=scores, **_: result, "cpu")
    for scores in (torch.ones(1, 2), torch.ones(3), [torch.ones(2)]):
        with pytest.raises(ValueError, match="concatenated score tensor"):
            read_logits_batch([read], lambda result=scores, **_: result, "cpu")


@pytest.mark.parametrize("method", ["full", "lora"])
def test_native_backprop_updates_only_selected_parameters(method):
    model = DecisionModel()
    if method == "lora":
        assert training.apply_lora(model, rank=2, alpha=4, dropout=0, targets={"q_proj"}) == [
            "model.layers.0.q_proj"
        ]
    else:
        assert set(training.mark_full_trainable(model)) == {
            "model.layers.0.q_proj.weight",
            "model.layers.0.q_proj.bias",
            "model.norm.weight",
            "model.norm.bias",
        }
    scorer = NativeScorer(model)
    sync = []
    scorer.set_requires_gradient_sync = sync.append
    prepare = NativeRows(model, None, 20)
    rows = [prepare(sample()), prepare(single_sample())]
    loss = training.native_backward(rows, [True, False], scorer, "cpu", 1, 1, 0, True)
    assert sync == [False, False, False, True]
    assert loss[0] > 0 and loss[1] == 0
    assert (
        not model.model.embed_tokens.weight.requires_grad and not model.lm_head.weight.requires_grad
    )
    assert all(
        p.grad is not None and p.grad.isfinite().all()
        for p in model.parameters()
        if p.requires_grad
    )
    assert any(p.grad.abs().sum() > 0 for p in model.parameters() if p.requires_grad)


@pytest.mark.parametrize("valid", [[True, True], [True, False]])
@pytest.mark.parametrize("kl_weight", [0, 0.2])
def test_native_batched_backprop_matches_serial_reference(valid, kl_weight):
    batched_model = DecisionModel()
    serial_model = deepcopy(batched_model)
    batched = NativeScorer(batched_model)
    serial = NativeScorer(serial_model)
    batched_sync, serial_sync = [], []
    batched.set_requires_gradient_sync = batched_sync.append
    serial.set_requires_gradient_sync = serial_sync.append
    prepare = NativeRows(batched_model, None, 20)
    rows = [prepare(sample()), prepare(single_sample())]

    actual = training.native_backward(
        rows,
        valid,
        batched,
        "cpu",
        1,
        sum(valid),
        kl_weight,
        True,
        batch_cap=2,
    )
    expected = training.native_backward(
        rows,
        valid,
        serial,
        "cpu",
        1,
        sum(valid),
        kl_weight,
        True,
    )

    torch.testing.assert_close(actual, expected)
    assert batched_model.batch_calls == 2
    assert batched_sync == [False, True]
    assert serial_sync == [False, False, False, True]
    for actual_parameter, expected_parameter in zip(
        batched_model.parameters(), serial_model.parameters(), strict=True
    ):
        torch.testing.assert_close(actual_parameter.grad, expected_parameter.grad)


def distributed_backward(rank, rendezvous, batched):
    dist.init_process_group(
        "gloo", rank=rank, world_size=2, init_method=rendezvous, timeout=timedelta(seconds=40)
    )
    try:
        torch.manual_seed(42)
        model = DecisionModel()
        reference = deepcopy(model)
        prepare = NativeRows(model, None, 20)
        rows = [prepare(sample()), prepare(single_sample())]
        wrapped = NativeScorer(model) if batched else model
        scorer = nn.parallel.DistributedDataParallel(wrapped)
        sync = []

        def set_sync(flag):
            sync.append(flag)
            scorer.require_backward_grad_sync = flag

        scorer.set_requires_gradient_sync = set_sync
        training.native_backward(
            [rows[rank]],
            [True],
            scorer,
            "cpu",
            2,
            2,
            0,
            True,
            batch_cap=2 if batched else None,
        )
        assert sync == ([False, True] if batched else [False, False, True])
        if batched:
            batch_sizes = []
            hook = model.forward_padded_decision_batch

            def record_batch(reads):
                batch_sizes.append(len(reads))
                return hook(reads)

            model.forward_padded_decision_batch = record_batch
            with torch.no_grad():
                actual = training.native_validation_logits(rows[rank], scorer, "cpu", 2, 2)
                expected = [
                    value
                    for read in rows[rank]["reads"]
                    for value in read_logits(read, model, "cpu")
                ]
            assert batch_sizes == [2, 1]
            assert len(actual) == len(expected) == len(rows[rank]["questions"])
            for actual_logits, expected_logits in zip(actual, expected, strict=True):
                torch.testing.assert_close(actual_logits, expected_logits)
        for row in rows:
            losses = [
                training.row_loss(q, values)
                for read in row["reads"]
                for q, values in zip(
                    read["questions"], read_logits(read, reference, "cpu"), strict=True
                )
            ]
            (torch.stack(losses).mean() / 2).backward()
        for actual, expected in zip(model.parameters(), reference.parameters(), strict=True):
            torch.testing.assert_close(actual.grad, expected.grad)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("batched", [False, True])
def test_uneven_native_reads_match_single_process_gradients(tmp_path, batched):
    mp.spawn(
        distributed_backward,
        args=((tmp_path / "rendezvous").as_uri(), batched),
        nprocs=2,
    )


def test_decision_config_overrides_set_existing_fields_and_change_the_record():
    overrides = parse_decision_config(
        ["decision_attention_layout=state_sees_no_questions", 'temperature={"choice": 2}']
    )
    assert overrides == {
        "decision_attention_layout": "state_sees_no_questions",
        "temperature": {"choice": 2},
    }
    config = DecisionConfig()
    before = decision_config_record(config)
    apply_decision_config(config, overrides)
    assert config.decision_attention_layout == "state_sees_no_questions"
    assert decision_config_record(config) != before
    assert decision_config_record(config) == decision_config_record(
        apply_decision_config(DecisionConfig(), overrides)
    )
    with pytest.raises(ValueError, match="no setting 'invented'"):
        apply_decision_config(DecisionConfig(), {"invented": 1})
    with pytest.raises(ValueError, match="NAME=VALUE"):
        parse_decision_config(["decision_attention_layout"])


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["--decision-config", "a=1"], "requires --native-decision"),
        (["--native-decision", "--decision-config", "a"], "NAME=VALUE"),
        (
            [
                "--native-decision",
                "--packed-read",
                "--decision-config",
                "decision_attention_layout=x",
            ],
            "--packed-read conflicts with --decision-config",
        ),
    ],
)
def test_decision_config_cli_checks(argv, message, capsys):
    from scripts.decision_model.evaluate import parse_args

    base = ["--checkpoint", "c", "--input", "i", "--output-dir", "o"]
    with pytest.raises(SystemExit):
        parse_args([*base, *argv])
    assert message in capsys.readouterr().err


def test_packed_read_with_native_decision_is_a_deprecated_decision_config_alias():
    from scripts.decision_model.evaluate import parse_args

    base = ["--checkpoint", "c", "--input", "i", "--output-dir", "o", "--native-decision"]
    with pytest.warns(FutureWarning, match="--decision-config decision_attention_layout="):
        args = parse_args([*base, "--packed-read"])
    assert args.decision_config == {"decision_attention_layout": "state_sees_no_questions"}
    assert args.packed_read is False
    with pytest.warns(FutureWarning):
        agreeing = parse_args(
            [
                *base,
                "--packed-read",
                "--decision-config",
                "decision_attention_layout=state_sees_no_questions",
            ]
        )
    assert agreeing.decision_config == args.decision_config


def test_decision_config_record_survives_save_and_reload(tmp_path):
    config = apply_decision_config(
        TransformersDecisionConfig(chat_template="{{ state }}\r\n{{ question }}"),
        {"temperature": {"choice": 2.0}},
    )
    config.save_pretrained(tmp_path)
    reloaded = TransformersDecisionConfig.from_pretrained(tmp_path)
    assert decision_config_record(reloaded) == decision_config_record(config)
    assert decision_config_record(reloaded) != decision_config_record(TransformersDecisionConfig())


def test_decision_config_overrides_reject_non_fields_and_refresh_processors():
    config = DecisionConfig()
    with pytest.raises(ValueError, match="no setting 'logits_processors'"):
        apply_decision_config(config, {"logits_processors": 1})
    with pytest.raises(ValueError, match="Invalid decision config"):
        apply_decision_config(DecisionConfig(), {"noul_options": ["yes", "no"]})
    assert config.logits_processors["choice"][0].temperature == 1.0
    apply_decision_config(config, {"temperature": {"choice": 3.0}})
    assert config.logits_processors["choice"][0].temperature == 3.0


def test_decision_config_overrides_run_model_specific_post_init():
    @dataclass
    class LayoutConfig(TransformersDecisionConfig):
        layout: str = "paired"

        def __post_init__(self):
            if self.layout == "legacy_shared":
                self.layout = "shared"
            if self.layout not in ("paired", "shared"):
                raise ValueError("unsupported layout")

        def validate(self):
            # Normalization must run before validation of the effective config.
            assert self.layout != "legacy_shared"

    config = LayoutConfig()
    with pytest.raises(ValueError, match="Invalid decision config: unsupported layout"):
        apply_decision_config(config, {"layout": "typo"})
    apply_decision_config(config, {"layout": "legacy_shared"})
    assert config.layout == "shared"
