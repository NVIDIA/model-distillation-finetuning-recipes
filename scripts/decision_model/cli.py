# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CLI options shared by the decision-model readout commands."""

import argparse
import warnings

# The setting --packed-read selected with --native-decision before --decision-config.
LEGACY_NATIVE_PACKED_READ = ("decision_attention_layout", "state_sees_no_questions")


def add_native_decision_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--native-decision",
        action="store_true",
        help="Use the Transformers decision interface supplied by the checkpoint",
    )
    parser.add_argument(
        "--decision-config",
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help=(
            "With --native-decision, set a field of the checkpoint's decision config "
            "(JSON value, else a string), e.g. a model-specific attention layout"
        ),
    )


def check_native_decision(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    from scripts.decision_model.native import parse_decision_config

    try:
        args.decision_config = parse_decision_config(args.decision_config)
    except ValueError as error:
        parser.error(str(error))
    if args.native_decision:
        if args.prompt_module:
            parser.error(
                "--native-decision uses checkpoint preparation and conflicts with --prompt-module"
            )
        if getattr(args, "packed_attention", "dense") != "dense":
            parser.error("--native-decision delegates packed attention to the checkpoint")
        if args.packed_read:
            name, value = LEGACY_NATIVE_PACKED_READ
            if name in args.decision_config and args.decision_config[name] != value:
                parser.error(f"--packed-read conflicts with --decision-config {name}=...")
            warnings.warn(
                "--packed-read with --native-decision is deprecated; use "
                f"--decision-config {name}={value}",
                FutureWarning,
                stacklevel=2,
            )
            args.decision_config[name] = value
            args.packed_read = False
            args.legacy_packed_read = args.decision_config == {name: value}
        return
    if args.decision_config:
        parser.error("--decision-config requires --native-decision")
    if args.packed_read and args.attn_implementation.startswith("flash_attention_"):
        parser.error(
            "--packed-read needs a query-by-key attention mask; use --attn-implementation sdpa"
        )
