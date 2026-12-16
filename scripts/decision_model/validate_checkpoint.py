#!/usr/bin/env python3
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verify an exported decision-model checkpoint and compare its CUDA readout paths."""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

from scripts.decision_model.checkpoint_manifest import (
    file_sha256,
    safetensors_inventory,
    weight_manifest,
)
from scripts.decision_model.cli import add_native_decision_argument, check_native_decision
from scripts.decision_model.targets import question_targets


def verify_export_checksums(checkpoint: Path) -> None:
    """Verify exported file hashes when SHA256SUMS is present."""
    path = checkpoint / "SHA256SUMS"
    if not path.is_file():
        return
    seen = set()
    for number, line in enumerate(path.read_text().splitlines(), 1):
        digest, separator, name = line.partition("  ")
        relative = PurePosixPath(name)
        if (
            not separator
            or not re.fullmatch(r"[0-9a-fA-F]{64}", digest)
            or not name
            or relative.is_absolute()
            or PureWindowsPath(name).drive
            or "\\" in name
            or ".." in relative.parts
            or relative.as_posix() != name
            or name in seen
            or name == "SHA256SUMS"
        ):
            raise ValueError(f"invalid checksum entry at {path}:{number}")
        seen.add(name)
        target = checkpoint / relative
        if not target.is_file() or file_sha256(target) != digest.lower():
            raise ValueError(f"export checksum mismatch for {name}")
    if not seen:
        raise ValueError(f"empty checksum manifest: {path}")


def verify_receipt(
    checkpoint: Path,
    *,
    method: str | None = None,
    prompt_module: Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    receipt = json.loads((checkpoint / "pure-pytorch-receipt.json").read_text())
    if not isinstance(receipt, dict):
        raise ValueError("checkpoint receipt must be a JSON object")
    replicated = receipt.get("state_dict_implementation") == "replicated-ddp-rank-zero"
    if replicated:
        if (
            receipt.get("fsdp2") is not False
            or receipt.get("method") != "lora"
            or receipt.get("native_decision") is not True
            or prompt_module is not None
        ):
            raise ValueError("replicated DDP receipt must identify native LoRA training")
    elif receipt.get("fsdp2") is not True:
        raise ValueError("checkpoint receipt does not identify FSDP2 or native LoRA DDP training")
    if receipt.get("method") not in {"lora", "full"}:
        raise ValueError("checkpoint receipt has an unsupported method")
    if method and receipt["method"] != method:
        raise ValueError(f"checkpoint method {receipt['method']} != expected {method}")
    manifest = weight_manifest(checkpoint)
    for receipt_key, manifest_key in (("model_sha256", "sha256"), ("model_bytes", "bytes")):
        if receipt.get(receipt_key) != manifest[manifest_key]:
            raise ValueError(f"checkpoint {receipt_key} does not match its receipt")
    if "index_sha256" in receipt and receipt["index_sha256"] != manifest.get("index_sha256"):
        raise ValueError("checkpoint index SHA-256 does not match its receipt")
    inventory = safetensors_inventory(checkpoint)
    count = receipt.get("tensor_count")
    if not isinstance(count, int) or isinstance(count, bool) or count != len(inventory):
        raise ValueError("checkpoint tensor count does not match its receipt")
    if (
        prompt_module is not None
        and receipt.get("prompt_module_sha256") is not None
        and file_sha256(prompt_module) != receipt["prompt_module_sha256"]
    ):
        raise ValueError("prompt module SHA-256 does not match the checkpoint receipt")
    verify_export_checksums(checkpoint)
    return receipt, manifest


def first_question_row(row: dict[str, Any]) -> dict[str, Any]:
    """One-question view of a row: a multi-question row keeps its first question."""
    reference = row.get("reference") if isinstance(row, dict) else None
    payload = row.get("input") if isinstance(row, dict) else None
    questions = payload.get("questions") if isinstance(payload, dict) else None
    if not isinstance(reference, dict) or "targets" not in reference:
        return row
    if not isinstance(questions, dict) or not questions:
        raise ValueError("Decision rows must contain at least one input question")
    targets = question_targets(row, questions)
    key = next(iter(questions))
    return {
        **row,
        "input": {**payload, "questions": {key: questions[key]}},
        "reference": {"target": targets[key]},
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    add_native_decision_argument(parser)
    parser.add_argument("--method", choices=("lora", "full"))
    parser.add_argument("--prompt-module", type=Path)
    parser.add_argument("--attn-implementation", default="sdpa")
    parser.add_argument(
        "--packed-read",
        action="store_true",
        help="Also read the example in the packed layout and report its prediction",
    )
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--atol", type=float, default=0.02)
    parser.add_argument("--rtol", type=float, default=0.01)
    parser.add_argument(
        "--padded-atol",
        type=float,
        default=0.5,
        help="Absolute tolerance for the padded-versus-unpadded read (bf16 rounding)",
    )
    args = parser.parse_args(argv)
    check_native_decision(parser, args)
    if args.max_tokens < 1:
        parser.error("--max-tokens must be positive")
    for name in ("atol", "rtol", "padded_atol"):
        value = getattr(args, name)
        if not math.isfinite(value) or value < 0:
            parser.error(f"--{name} must be finite and non-negative")
    return args


def validate_native_row(model, tokenizer, row, args, device):
    """Compare the training path with model.decide() for one row of a native decision model.

    The training path reads each prepared read through the model's forward (as
    fine-tuning does), then applies the decision config's logits processors.
    """
    import torch
    from transformers.decision.modeling_utils import process_scores

    from scripts.decision_model.native import NativeRows, read_scores

    prepare = NativeRows(model, tokenizer, args.max_tokens)
    example = prepare(row)
    if example is None:
        raise ValueError("first validation prompt exceeds --max-tokens")
    served = {}
    results = {}
    with torch.inference_mode():
        for inputs, questions in prepare.config.prepare_inputs(row["input"], tokenizer):
            scores = model.decide(**inputs, decision_questions=questions)
            for q, values in zip(questions, scores, strict=True):
                served[q.name] = (list(q.options), q, values.float().cpu())
        for read in example["reads"]:
            keys = [question["key"] for question in read["questions"]]
            trained = process_scores(
                prepare.config,
                read["inputs"]["input_ids"],
                read["inputs"]["marks"],
                [served[key][1] for key in keys],
                [values.cpu() for values in read_scores(read, model, device)],
            )
            for question, logits in zip(read["questions"], trained, strict=True):
                key = question["key"]
                labels, _, serving = served.pop(key)
                logits = logits.float()
                if labels != question["labels"] or not torch.isfinite(logits).all():
                    raise ValueError(f"Invalid native readout for question {key!r}")
                torch.testing.assert_close(logits, serving, atol=args.atol, rtol=args.rtol)
                results[key] = {
                    "gold": labels[question["gold"]],
                    "prediction": labels[logits.argmax().item()],
                    "max_logit_difference": (logits - serving).abs().max().item(),
                }
    if served:
        raise ValueError("Native readout omitted questions")
    return results


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    import torch
    from transformers import AutoTokenizer

    from scripts.decision_model.native import load_decision_model
    from scripts.decision_model.runtime import (
        DecisionRows,
        Scorer,
        batched_option_logits,
        enable_bidirectional,
        packed_option_logits,
        resolve_prompt_module,
    )

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for checkpoint validation")
    prompt_module = (
        None if args.native_decision else resolve_prompt_module(args.checkpoint, args.prompt_module)
    )
    receipt, _ = verify_receipt(args.checkpoint, method=args.method, prompt_module=prompt_module)
    if bool(receipt.get("native_decision")) != args.native_decision:
        raise ValueError(
            "Readout interface must match the native_decision setting in the export receipt"
        )
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, trust_remote_code=True)
    with args.data.open() as handle:
        first_line = next((line for line in handle if line.strip()), None)
    if first_line is None:
        raise ValueError("validation data contains no rows")
    row = json.loads(first_line)
    device = torch.device("cuda", 0)
    model = (
        load_decision_model(
            args.checkpoint,
            native=args.native_decision,
            trust_remote_code=True,
            dtype=torch.bfloat16,
            attn_implementation=args.attn_implementation,
        )
        .to(device)
        .eval()
    )
    if args.native_decision:
        from scripts.decision_model.native import apply_decision_config, decision_config_record

        # Exports carry their decision config; settings given here must agree with it.
        apply_decision_config(model.decision_config, args.decision_config)
        if "decision_config" in receipt:
            if decision_config_record(model.decision_config) != receipt["decision_config"]:
                raise ValueError(
                    "Reloaded decision config differs from the export receipt; the model's "
                    "from_pretrained may not reload all decision-config fields"
                )
        elif getattr(model.decision_config, "decision_attention_layout", None) != receipt.get(
            "decision_attention_layout"
        ):
            # Receipts written before decision_config was recorded.
            raise ValueError("Reloaded decision layout differs from the export receipt")
        results = validate_native_row(model, tokenizer, row, args, device)
        print(
            json.dumps(
                {
                    "method": receipt["method"],
                    "tensor_count": receipt["tensor_count"],
                    "questions": results,
                },
                indent=2,
            )
        )
        return
    prepare = DecisionRows(tokenizer, prompt_module, args.max_tokens)
    packed_prepare = (
        DecisionRows(tokenizer, prompt_module, args.max_tokens, packed_read=True)
        if args.packed_read
        else None
    )
    example = prepare(first_question_row(row) if args.packed_read else row)
    if example is None:
        raise ValueError("first validation prompt exceeds --max-tokens")
    # Compare the standard encoder entrypoint with the batched scorer used by
    # training and evaluation. This one-row check has no padding on either path.
    for layer in model.encoder.layers:
        layer.self_attn.diffusion_lm = True
    inputs = torch.tensor([example["ids"] + [int(model.mask_token_id)]], device=device)
    with torch.inference_mode():
        hidden = model.encoder(
            input_ids=inputs,
            use_cache=False,
            use_causal_mask=False,
            is_training=False,
        ).last_hidden_state
        serving_logits = model.diffusion_head(hidden[:, -1]).float()[0, example["cand"]]
        enable_bidirectional(model)
        shared_logits = batched_option_logits(
            [example], Scorer(model).eval(), mask_id=int(model.mask_token_id), device=device
        )[0]
        torch.testing.assert_close(
            shared_logits,
            serving_logits,
            atol=args.atol,
            rtol=args.rtol,
            msg="standard encoder and shared decision scorer logits differ",
        )
        # Read the same example right-padded inside a batch with a longer row.
        # Padded reads use a masked attention kernel, so in bf16 they can differ
        # from the unpadded read by about one rounding step; a masking error
        # moves the logits much further.
        longer = dict(
            example, ids=example["ids"] + example["ids"][: max(1, len(example["ids"]) // 2)]
        )
        padded_logits = batched_option_logits(
            [example, longer], Scorer(model).eval(), mask_id=int(model.mask_token_id), device=device
        )[0]
        torch.testing.assert_close(
            padded_logits,
            shared_logits,
            atol=args.padded_atol,
            rtol=args.rtol,
            msg="padded and unpadded decision scorer logits differ",
        )
        probabilities = shared_logits.softmax(-1).cpu().tolist()
        packed = None
        if packed_prepare is not None:
            packed_example = packed_prepare(row)
            if packed_example is None:
                raise ValueError("first validation prompt exceeds --max-tokens when packed")
            packed_logits = packed_option_logits(
                [packed_example],
                Scorer(model).eval(),
                mask_id=int(model.mask_token_id),
                device=device,
            )[0]
            packed = []
            for question, logits in zip(packed_example["questions"], packed_logits, strict=True):
                values = logits.softmax(-1).cpu().tolist()
                if not values or not all(math.isfinite(value) for value in values):
                    raise ValueError("checkpoint produced non-finite packed probabilities")
                packed.append(
                    {
                        "key": question["key"],
                        "gold": question["labels"][question["gold"]],
                        "prediction": question["labels"][
                            max(range(len(values)), key=values.__getitem__)
                        ],
                        "probability_sum": sum(values),
                    }
                )
    if not probabilities or not all(math.isfinite(value) for value in probabilities):
        raise ValueError("checkpoint produced non-finite probabilities")
    labels = example["labels"]
    result = {
        "checkpoint": str(args.checkpoint),
        "method": receipt["method"],
        "tensor_count": receipt["tensor_count"],
        "device": torch.cuda.get_device_name(device),
        "labels": len(labels),
        "gold": labels[example["gold"]],
        "prediction": labels[max(range(len(labels)), key=probabilities.__getitem__)],
        "probability_sum": sum(probabilities),
        "max_logit_difference": float((shared_logits - serving_logits).abs().max()),
        "max_padded_logit_difference": float((padded_logits - shared_logits).abs().max()),
        "atol": args.atol,
        "rtol": args.rtol,
        "padded_atol": args.padded_atol,
    }
    if packed is not None:
        result["packed_read"] = packed
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
