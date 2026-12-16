# Decision model fine-tuning with PyTorch

This recipe shows how to fine-tune a decision model in PyTorch using financial
news classification as an example. Both LoRA and full fine-tuning minimize
cross-entropy over each question's options.

Run the commands below from the repository root in the same Bash session.

## Prerequisites

Use the shared [environment setup](../README.md#requirements) and
[container](../README.md#container) from the repository README.

Use NVIDIA GPUs and a reviewed, immutable checkpoint snapshot. Model loading uses
`trust_remote_code=True`. Choose the interface your checkpoint implements.

### Nemotron 3.5 Decision

Use Transformers 5.24 or later with
[Nemotron 3.5 Decision 8B BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16).
With `--native-decision`, the checkpoint supplies the prompt. Skip the template
and leave `PROMPT_MODULE` unset.

```bash
export CHECKPOINT=nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16
export MODEL_REVISION=23d5cfcfa6df559b92b1d4be81c7d980055f829e
```

Set the [data paths](#paths-and-run-metadata), then [prepare the data](#1-convert-chat-data).
The [native BF16 commands](#native-bf16-example-on-four-gb200s) pass
`--model-revision "$MODEL_REVISION"` to the trainer.

### Transformers decision interface

Use `--native-decision` for checkpoints that load with `AutoModelForDecision`
(Transformers 5.24 or later). Pass it to the trainer, checkpoint validator, and
evaluator in place of any `--prompt-module` argument. The Transformers decision
API is experimental and may change between releases.

For other native checkpoints, set `CHECKPOINT` to a local snapshot directory
or Hub model ID. For Hub models, set `MODEL_REVISION` to the commit SHA.

The recipe passes each row's `input` to the checkpoint's decision config and
calls the model's forward as `DecisionMixin.decide` does, with gradients:

```python
for inputs, questions in model.decision_config.prepare_inputs(row["input"], tokenizer):
    marks = inputs.pop("marks")
    scores = model(
        marks=marks[None],
        num_options=torch.tensor([[len(q.options) for q in questions]]),
        question_type_ids=torch.tensor(
            [[Question.questions_types.index(q.type) for q in questions]]
        ),
        **inputs,
    )
    per_question = scores.split([len(q.options) for q in questions])
```

The checkpoint owns its prompt, option labels, readout, and attention, including
whether several questions about one state share a read. A row's loss is the mean
over its questions.

Training minimizes cross-entropy over the raw scores, and the validation metrics
in `validation.jsonl` use them too. `evaluate.py` and `validate_checkpoint.py`
apply the decision config's logits processors (for example, per-type
temperature) as `decide()` does when serving, so their probabilities match
served ones. Fine-tuning does not refit a temperature: the export keeps the
source checkpoint's, so recalibrate on validation data if calibrated
probabilities matter.

Set model-specific decision-config fields with `--decision-config NAME=VALUE`
(repeatable; JSON values). Only existing fields are accepted. Overrides run the
config's initialization and validation hooks before input preparation. For example,
a checkpoint whose decision config has a `decision_attention_layout` field can
train with a shared-state layout:

```bash
--native-decision --decision-config decision_attention_layout=state_sees_no_questions
```

The export writes the effective decision config (`decision.json` and its
template), and the receipt records its class and a SHA-256 of those files.
`validate_checkpoint.py` reloads the export and fails if the reloaded config
differs; `evaluate.py` warns. Fields of a model's own decision-config subclass
reload only if the model's `from_pretrained` loads that subclass (remote-code
decision models typically do); Transformers' default loader keeps only the base
`DecisionConfig` fields. Each native forward processes one prepared read. A
per-device batch can include several rows, and `--max-tokens` applies to each read.
Every rank runs the same number of forward and backward passes per
microbatch, even when rows prepare different numbers of reads. `--packed-read`
(section 6) is the prompt-module packer; with `--native-decision`, choose the
layout through `--decision-config`.
`--native-decision --packed-read` still works as a deprecated alias for
`--decision-config decision_attention_layout=state_sees_no_questions`. Backbones
expose `model.layers` and `model.norm` (or `encoder.layers` and `encoder.norm`).

### Prompt-module interface

The script expects `encoder.layers`, `encoder.norm`, a diffusion head, and a mask-token ID.

The encoder also needs `embed_tokens` and `rotary_emb`; each layer's `self_attn`
must expose `diffusion_lm` and `is_causal`. Decoder calls must match the
[shared readout](../scripts/decision_model/runtime.py). By default, the model
must support `gradient_checkpointing_enable`; use `--no-grad-checkpointing`
otherwise.

Supply a self-contained prompt module with `--prompt-module`: one Python file
with its prompt helpers, loadable without the original source checkout. Exports
include it as `decision_prompt.py` for validation and evaluation.

Keep prompt-specific defaults and configuration handling in your supplied
module, and record any overrides with the run.

For the prompt-module interface, set the checkpoint path and copy the
[template](../templates/decision_prompt.py) to a writable directory.

```bash
export CHECKPOINT=/models/decision-model
export PROMPT_MODULE=/path/to/your/decision_prompt.py
cp -n templates/decision_prompt.py "$PROMPT_MODULE"
```

Set `OPTION_CODES` and implement `_prompt_token_ids` to match your decision
model's serving format and tokenization. The template provides `candidate_codes`
and `prepare_questions`, including option ordering; the script appends the mask
token. See the [synthetic example](../examples/decision_model/prompt_module.py)
for a completed implementation.

### Paths and run metadata

For either interface, use new, writable output directories outside the source
checkout.

```bash
export CHAT_JSONL="$PWD/examples/decision_model/chat.jsonl"
export TAXONOMY="$PWD/examples/decision_model/taxonomy.json"
export DATA_ROOT=/outputs/decision/data
export TRAIN_JSONL="$DATA_ROOT/train.jsonl"
export VALIDATION_JSONL="$DATA_ROOT/validation.jsonl"
export TEST_JSONL="$DATA_ROOT/test.jsonl"
export RUN_ROOT=/outputs/decision/runs
export RESULTS_ROOT=/outputs/decision/results
export CODE_COMMIT="$(git rev-parse HEAD)"
```

If using a container, export `CONTAINER_IMAGE` with its actual
`name@sha256:<digest>`. Save the working-tree status (`git status --short`),
installed runtime versions, and GPU type and count with the run record.

Use a fixed version of the model and tokenizer. For Hugging Face models,
specify the version with `--model-revision <commit>`. Save your fine-tuning command
and settings so you can repeat the run. See the
[reproducibility guide](reproducibility.md)
for details.

## Files

- `examples/decision_model/`: synthetic chat data, taxonomy, and prompt example.
- `templates/decision_prompt.py`: starter module to adapt to your decision model.
- `scripts/decision_model/convert_chat.py`: chat examples with category labels to
  decision rows.
- `scripts/decision_model/split_data.py`: stratified train/validation/test splits.
- `scripts/decision_model/finetune_fsdp2.py`: LoRA and full fine-tuning.
- `scripts/decision_model/native.py`: rows, scores, and decision-config settings
  through the Transformers decision interface (`--native-decision`).
- `scripts/decision_model/runtime.py`: prompt-module loading, input validation,
  batching, packed reads, and bidirectional option-code readout shared by
  fine-tuning/evaluation.
- `scripts/shared/fsdp2_common.py`: shared FSDP2, scheduling, and checkpoint helpers.
- `scripts/decision_model/checkpoint_manifest.py`: checkpoint inventory and checksums.
- `scripts/decision_model/validate_checkpoint.py`: manifest verification, CUDA reload,
  and score checks for both model interfaces.
- `scripts/decision_model/evaluate.py`: multi-GPU checkpoint inference.
- `scripts/decision_model/score.py`: classification metrics.

## 1. Convert chat data

Store one JSON object per line (**JSONL**). Each row contains the text as a
`user` message and its category as the final `assistant` message, wrapped in
double brackets:

```jsonl
{"id":"finance-001","messages":[{"role":"user","content":"Example Corp acquired Sample Labs."},{"role":"assistant","content":"[[acquisition]]"}]}
{"id":"finance-002","messages":[{"role":"user","content":"Example Bank and Sample Pay announced a payments partnership."},{"role":"assistant","content":"[[partnership]]"}]}
```

The converter uses the last user message. IDs are optional, but must be unique
when provided.

The **taxonomy** defines the question and descriptions of at least two
categories:

```json
{
  "question": "Which event best describes this financial news headline?",
  "labels": {
    "acquisition": "One company buys another company or business.",
    "partnership": "Companies announce an agreement to work together.",
    "earnings": "A company reports its financial results.",
    "other": "The headline describes none of the listed events."
  }
}
```

Assistant labels must exactly match taxonomy keys, including case. The paths
above select the supplied [chat data](../examples/decision_model/chat.jsonl) and
[taxonomy](../examples/decision_model/taxonomy.json).

Convert the data:

```bash
python -m scripts.decision_model.convert_chat \
  --input "$CHAT_JSONL" \
  --taxonomy "$TAXONOMY" \
  --output "$DATA_ROOT/decisions.jsonl"
```

For a separate text field, add `--state-field headline`. Optional `soft_labels`
map taxonomy keys to non-negative weights with a positive total; weights are
normalized, and the assistant label is still required. Use the converter's
`--help` for other options.

Create train, validation, and test splits. Use validation for checkpoint selection
and reserve test for the final evaluation:

```bash
python -m scripts.decision_model.split_data \
  --input "$DATA_ROOT/decisions.jsonl" \
  --train-output "$TRAIN_JSONL" \
  --validation-output "$VALIDATION_JSONL" \
  --test-output "$TEST_JSONL" \
  --validation-fraction 0.05 \
  --test-fraction 0.05 \
  --seed 101
```

Fractions target 90% train, 5% validation, and 5% test. Each category needs at
least three examples; the script reserves one per split and verifies all
per-category counts. Rounding gives 12/4/4 rows for the supplied examples.
Split metadata records counts, checksums, and the stratification result.

## 2. Fine-tune

The examples start with one row on each of four GPUs for a global batch of four.
Tune the batch size for your model, data, and GPU memory.

`--epochs 1` runs one pass over the train data. The script calculates the
optimizer-step count from the usable dataset size and global batch. Change
`--epochs` to run more passes, or use `--max-steps` for a fixed step budget.

Prompts exceeding `--max-tokens` (default: 8192) are excluded from fine-tuning.
`usable_train_rows` in `config.json` records the remaining count.

### LoRA

```bash
torchrun --standalone --nproc-per-node=4 --module scripts.decision_model.finetune_fsdp2 \
  --method lora \
  --checkpoint "$CHECKPOINT" \
  --prompt-module "$PROMPT_MODULE" \
  --train "$TRAIN_JSONL" \
  --output "$RUN_ROOT/lora" \
  --lr 3e-5 \
  --batch 4 \
  --per-device-batch-size 1 \
  --rank 32 \
  --alpha 64 \
  --epochs 1 \
  --no-save-best
```

### Full fine-tuning

```bash
torchrun --standalone --nproc-per-node=4 --module scripts.decision_model.finetune_fsdp2 \
  --method full \
  --checkpoint "$CHECKPOINT" \
  --prompt-module "$PROMPT_MODULE" \
  --train "$TRAIN_JSONL" \
  --output "$RUN_ROOT/full" \
  --lr 1e-6 \
  --batch 4 \
  --per-device-batch-size 1 \
  --epochs 1 \
  --no-save-best
```

LoRA fine-tunes projection adapters. Full fine-tuning updates the backbone layers
and final norm while keeping embeddings and the output head frozen.

`--batch` is the global batch and must be divisible by the per-device batch
multiplied by the GPU count. The script uses gradient accumulation when
needed. For a matched method comparison, use the same batch, data, and GPUs.

The commands export `last/` for evaluation in step 5. To select a checkpoint
during fine-tuning, add `--eval "$VALIDATION_JSONL" --eval-every <steps>` and omit
`--no-save-best`.

### Native BF16 example on four GB200s

Use your BF16 decision checkpoint with its default decision config. For a Hub
checkpoint, set `MODEL_REVISION` to the reviewed commit SHA.

With the bundled 12 training rows, a global batch of 4 gives three optimizer
steps per epoch when all rows fit the token limit. The larger four-GPU run
used `--batch 768 --per-device-batch-size 192`. Check the learning rate on
validation data when changing the checkpoint or batch size.

- **LoRA uses DDP.** LoRA updates fewer parameters, but the adapters add many
  small matrix multiplies to the forward and backward passes. DDP doesn't remove
  that compute. When the frozen backbone fits on each GPU, keeping a local
  copy avoids gathering backbone weights, and only the adapter gradients are
  synchronized once per optimizer step.
- **Full fine-tuning uses grouped FSDP2.** Sharding saves memory when training
  the backbone, and the grouped schedule reuses gathered weights across reads.

The commands select both fast paths explicitly. Without those flags, LoRA
uses FSDP2 and full fine-tuning uses the lower-memory legacy FSDP2 schedule.

```bash
BF16_ARGS=(
  --native-decision
  --checkpoint "$CHECKPOINT"
  --train "$TRAIN_JSONL"
  --attn-implementation sdpa --max-tokens 8192
  --batch 4 --per-device-batch-size 1
  --epochs 1 --warmup 0.05 --seed 101 --no-save-best
)
if [[ ! -d "$CHECKPOINT" ]]; then
  BF16_ARGS+=(--model-revision "${MODEL_REVISION:?Set MODEL_REVISION to the Hub commit SHA}")
fi

torchrun --standalone --nproc-per-node=4 --module scripts.decision_model.finetune_fsdp2 \
  "${BF16_ARGS[@]}" --method full --fsdp-read-schedule grouped --lr 5e-6 \
  --output "$RUN_ROOT/full-bf16"

torchrun --standalone --nproc-per-node=4 --module scripts.decision_model.finetune_fsdp2 \
  "${BF16_ARGS[@]}" --method lora --lora-backend ddp --lr 3e-4 \
  --rank 32 --alpha 64 --dropout 0 --output "$RUN_ROOT/lora-bf16"
```

Both commands export `${METHOD}-bf16/last` under `$RUN_ROOT`. Follow
[export validation](#4-export-and-validate) and [validation scoring](#5-evaluate-and-score)
before choosing a run.

### Advanced training controls

- **Full fine-tuning memory:** `--fsdp-read-schedule grouped` keeps gathered
  weights across native reads, runs up to four separate forwards per backward,
  and disables activation checkpointing. It requires FSDP2 runtime reshard
  controls and cannot be combined with CPU offload. This does not change the
  optimizer batch or the model's readout. Measure memory on representative long
  inputs after the optimizer initializes. Use the generic `legacy` default
  (or `--fsdp-read-schedule legacy`) for lower memory and older checkpoints
  saved with that schedule. Resume with the same schedule as the original run.
- **LoRA memory and resume:** FSDP2 is the generic LoRA default. Native LoRA
  can use `--lora-backend ddp` if the frozen replica, adapters, optimizer state,
  and activations fit on every GPU and all targeted projections participate in
  each read. DDP uses FP32 adapter weights, synchronizes adapter gradients on
  the last backward of each optimizer step, and disables activation
  checkpointing. Use FSDP2 when you need sharding, `--cpu-offload`, or
  distributed save/resume. Both backends export merged Hugging Face weights.
- **DDP adapter fusion:** During native BF16 DDP training with zero LoRA
  dropout, sibling adapters that receive the same input can share their first
  matrix multiply. The recipe detects this at runtime, without relying on
  projection names. It uses the separate multiplies when reuse is unsafe.
  Adapter targets, inference, and the export format are unchanged. The fused
  gradient accumulation can produce small floating-point differences.
- **DDP rank balance:** Native DDP LoRA balances complete microbatches by
  canonical read length when LoRA dropout is zero and `--length-ordered` is
  off. It keeps batch membership and option-shuffle seeds unchanged, but a
  different accumulation order can change floating-point results. Use
  `--no-lora-balance-by-length` to restore contiguous assignment.
- **Other controls:** The CLI help lists optimizer and loss settings, LoRA
  targets, attention and packing overrides, export choices, and diagnostics.
  `--train-limit`, `--eval-limit`, and `--length-ordered` are for probes, not
  production validation. `--expected-lora-modules` and
  `--expected-trainable-parameters` are optional architecture checks for a
  pinned model. `--no-grad-checkpointing` is also available when using the
  legacy FSDP2 schedule.

```bash
python -m scripts.decision_model.finetune_fsdp2 --help
```

## 3. Resume fine-tuning

FSDP2 supports distributed save/resume; DDP LoRA does not. Save a distributed
checkpoint and resume in a new output directory with the same model, data,
GPU count, training settings, and total epoch or step budget. The commands
below use a prompt module. For native full fine-tuning, reuse the original
training command, changing only the output and adding the save or resume
arguments shown below.

Choose `lora` or `full`. Set `STOP_STEP` to the absolute optimizer-step number
at which to pause, below the run's total steps:

```bash
export METHOD=lora  # or full
export STOP_STEP="<pause-step>"
```

Run the first part and save its fine-tuning state:

```bash
torchrun --standalone --nproc-per-node=4 --module scripts.decision_model.finetune_fsdp2 \
  --method "$METHOD" \
  --checkpoint "$CHECKPOINT" \
  --prompt-module "$PROMPT_MODULE" \
  --train "$TRAIN_JSONL" \
  --output "$RUN_ROOT/${METHOD}-part-1" \
  --batch 4 \
  --per-device-batch-size 1 \
  --epochs 1 \
  --stop-step "$STOP_STEP" \
  --save-dcp "$RUN_ROOT/${METHOD}-dcp" \
  --no-save-best
```

Resume from the saved `step_<n>` directory and complete the run:

```bash
torchrun --standalone --nproc-per-node=4 --module scripts.decision_model.finetune_fsdp2 \
  --method "$METHOD" \
  --checkpoint "$CHECKPOINT" \
  --prompt-module "$PROMPT_MODULE" \
  --train "$TRAIN_JSONL" \
  --output "$RUN_ROOT/${METHOD}-part-2" \
  --batch 4 \
  --per-device-batch-size 1 \
  --epochs 1 \
  --resume "$RUN_ROOT/${METHOD}-dcp/step_${STOP_STEP}" \
  --no-save-best
```

## 4. Export and validate

Fine-tuning automatically exports a complete Hugging Face checkpoint in `last/`.
LoRA adapters are merged into the base weights.

Select `METHOD=lora` or `METHOD=full`, then use the block that matches how
you trained the model.

For the prompt-module examples:

```bash
export METHOD=lora  # or full
export FINETUNED_CHECKPOINT="$RUN_ROOT/$METHOD/last"
READOUT_ARGS=()
```

For the native BF16 example:

```bash
export METHOD=lora  # or full
export FINETUNED_CHECKPOINT="$RUN_ROOT/${METHOD}-bf16/last"
READOUT_ARGS=(--native-decision)
```

For a resumed run, set `FINETUNED_CHECKPOINT` to
`$RUN_ROOT/${METHOD}-part-2/last`.

If you enabled validation-based checkpoint selection, use the corresponding
`best/` directory instead. For other native exports, use their actual path
and keep `READOUT_ARGS=(--native-decision)`.

Validate the checkpoint on one GPU:

```bash
CUDA_VISIBLE_DEVICES=0 python -m scripts.decision_model.validate_checkpoint \
  --checkpoint "$FINETUNED_CHECKPOINT" \
  --data "$VALIDATION_JSONL" \
  --method "$METHOD" "${READOUT_ARGS[@]}"
```

The validator checks the exported files and reloads the model on one GPU. On
the first validation example, it checks native scores against `model.decide()`
or, for a prompt module, compares the encoder and shared scorer and checks a
right-padded read. The prompt-module padded check allows `--padded-atol`
(default 0.5) for BF16 kernel rounding.

Exports copy the base checkpoint's configuration. If it carries serving-mode
keys that fine-tuning did not train for (for example a shared-context read
flag), omit them with `--drop-config-key <key>` during fine-tuning so the export
is served the way it was trained.

## 5. Evaluate and score

For each candidate, use the checkpoint and `READOUT_ARGS` from step 4. Score the
same validation data and taxonomy for both methods. Use a new directory per run;
add a run name to `EVAL_DIR` when comparing multiple candidates for one method.

```bash
export EVAL_JSONL="$VALIDATION_JSONL"
export EVAL_DIR="$RESULTS_ROOT/${METHOD}-validation"
```

Run the evaluator:

```bash
python -m scripts.decision_model.evaluate \
  --checkpoint "$FINETUNED_CHECKPOINT" \
  --input "$EVAL_JSONL" \
  --output-dir "$EVAL_DIR" \
  --gpus 0,1,2,3 "${READOUT_ARGS[@]}"
```

Score the predictions and save JSON and Markdown reports:

```bash
python -m scripts.decision_model.score \
  --references "$EVAL_JSONL" \
  --predictions "$EVAL_DIR/predictions.jsonl" \
  --taxonomy "$TAXONOMY" \
  --run-metadata "$EVAL_DIR/run.json" \
  --output-json "$EVAL_DIR/score.json" \
  --output-markdown "$EVAL_DIR/score.md"
```

Reports include accuracy, F1, log loss, and calibration metrics. Evaluation
requires complete coverage; scoring also verifies the supplied run metadata
against the input and prediction files.

After selecting checkpoints on validation, repeat the evaluation and scoring
commands with the selected checkpoint for each method and these settings:

```bash
export EVAL_JSONL="$TEST_JSONL"
export EVAL_DIR="$RESULTS_ROOT/${METHOD}-test"
```

## 6. State-blind packing with a prompt module

Some decision models serve several questions about one state in a single
sequence: the state once, then each question followed by its own mask token.
To fine-tune such a model, add `--packed-read` to train in the same layout:

```text
[state][question 1 ... mask][question 2 ... mask] ... [question n ... mask]
```

- The state attends only to the state, so it is encoded without seeing any
  question (state-blind).
- Each question attends to the state and to itself, never to another question.
- Question positions restart after the state.
- Each question is read at its own mask token, with the same loss as a single
  read. A row's loss is the mean over its questions.

A question's answer therefore does not depend on which or how many other
questions share its sequence. The flag is off by default; without it, training
and evaluation are unchanged.

### Prompt module

Set `STATE_END_TOKEN` to the special token your decision model uses to mark
the end of the state. Your prompt module returns its ID from
`state_end_token_id(tokenizer)`. The token must occur exactly once in each
prepared prompt. Every question about the same state must
share the same token IDs up to and including this token. The
[template](../templates/decision_prompt.py) and the
[synthetic example](../examples/decision_model/prompt_module.py) include both.

### Data

One-question rows from step 1 work unchanged; each is read as a one-question
pack. A row may also hold several questions about one state, with one target per
question key:

```jsonl
{"id":"news-007","input":{"state":"Example Corp acquired Sample Labs.","questions":{"event":{"type":"choice","instructions":"Which event best describes this headline?","criteria":{"acquisition":"One company buys another.","other":"None of the listed events."}},"sector":{"type":"choice","instructions":"Which sector is the buyer in?","criteria":{"technology":"Software or hardware.","finance":"Banking or payments."}}}},"reference":{"targets":{"event":"acquisition","sector":"technology"}}}
```

Use exactly one target format per row. `soft_labels` apply to one-question
rows with `reference.target`. A row whose packed sequence exceeds
`--max-tokens` is excluded, as in section 2.

Run the split command from section 1 on the complete labeled JSONL. When any
row uses `reference.targets`, it groups rows with the same `input.state` and
uses SciPy to assign whole states to train, validation, and test. It balances
row and question-label counts toward the requested fractions. Each observed
question-label pair must occur in at least three distinct states. If their
overlap makes full coverage impossible, splitting fails before writing the
outputs. The split metadata records row counts and per-question label counts.

### Commands

Add `--packed-read` to the trainer, checkpoint validator, and evaluator:

```bash
torchrun --standalone --nproc-per-node=4 --module scripts.decision_model.finetune_fsdp2 \
  --method lora \
  --checkpoint "$CHECKPOINT" \
  --prompt-module "$PROMPT_MODULE" \
  --train "$TRAIN_JSONL" \
  --output "$RUN_ROOT/lora-packed" \
  --lr 3e-5 \
  --batch 4 \
  --per-device-batch-size 1 \
  --rank 32 \
  --alpha 64 \
  --epochs 1 \
  --packed-read \
  --no-save-best

CUDA_VISIBLE_DEVICES=0 python -m scripts.decision_model.validate_checkpoint \
  --checkpoint "$RUN_ROOT/lora-packed/last" \
  --data "$VALIDATION_JSONL" \
  --method lora \
  --packed-read

python -m scripts.decision_model.evaluate \
  --checkpoint "$RUN_ROOT/lora-packed/last" \
  --input "$VALIDATION_JSONL" \
  --output-dir "$RESULTS_ROOT/lora-packed-validation" \
  --gpus 0,1,2,3 \
  --packed-read
```

With `--packed-read`, the validator also reads the first validation row packed
and reports its prediction for every question.

The trainer logs both `rows` and `questions` in `validation.jsonl`.
Validation accuracy and cross-entropy are averaged over questions.

### Optional FlexAttention backend

Packed reads use SDPA with a dense token-pair mask by default. FlashAttention 2
cannot represent this mask. On PyTorch builds with
FlexAttention support, the equivalent block mask avoids carrying a dense
additive mask through every attention layer:

```bash
torchrun --standalone --nproc-per-node=4 --module scripts.decision_model.finetune_fsdp2 \
  ... \
  --packed-read \
  --packed-attention flex \
  --attn-implementation flex_attention
```

`--packed-attention flex` requires both other options shown above. The dense
backend remains the portable default. FlexAttention performance and memory use
are hardware-, shape-, and PyTorch-version-dependent, so benchmark both methods
at the intended production batch size before selecting it. PyTorch may
materialize a temporary boolean mask while constructing the BlockMask.

### Evaluate several questions per state

With `--packed-read`, evaluation rows may also hold several questions about one state.
The evaluator reads each row once, in one packed sequence, and writes one
prediction per question. One-question rows keep the one-answer-per-row record:

```jsonl
{"id":"news-007","questions":{"event":{"probs":{"acquisition":0.97,"other":0.03},"pred":"acquisition"},"sector":{"probs":{"technology":0.88,"finance":0.12},"pred":"technology"}}}
{"id":"news-008","probs":{"acquisition":0.04,"partnership":0.91,"earnings":0.02,"other":0.03},"pred":"partnership"}
```

Each question gets the same token IDs, positions, and attention as in a
one-question pack of the same state. When the references hold
`reference.targets`, the scorer reports accuracy, log loss, and Brier score per
question, accuracy by question key, and the share of rows with every question
correct. The bundled single-question rows require `--taxonomy`. You can omit
it for references with per-question targets.

```bash
python -m scripts.decision_model.score \
  --references "$VALIDATION_JSONL" \
  --taxonomy "$TAXONOMY" \
  --predictions "$RESULTS_ROOT/lora-packed-validation/predictions.jsonl" \
  --run-metadata "$RESULTS_ROOT/lora-packed-validation/run.json" \
  --output-json "$RESULTS_ROOT/lora-packed-validation/score.json" \
  --output-markdown "$RESULTS_ROOT/lora-packed-validation/score.md"
```

## CPU checks

Tests use synthetic fixtures and require no model downloads:

```bash
python -m pytest -m "not gpu and not distributed and not slow and not requires_model"
```

## GPU checks

To exercise native full and LoRA fine-tuning, export, reload, and evaluation
with your own checkpoint, set its local snapshot path. The basic smoke tests
use up to two visible NVIDIA GPUs and write a full export for each method.
Optionally set `DECISION_CONFIG=NAME=VALUE` to check that a LoRA export
preserves an override.

```bash
DECISION_CHECKPOINT=/models/decision-model \
  python -m pytest -q tests/decision_model/test_native_checkpoint_gpu.py -k finetune_and_reload
```

The distributed cases use two GPUs by default (`DECISION_GPU_WORLD_SIZE=4` for
four). They check grouped full tuning and DDP LoRA with uneven reads, gradient
accumulation, and a padded tail. Use a model configuration that prepares the
two test questions as separate reads. See the [test file](../tests/decision_model/test_native_checkpoint_gpu.py)
for the grouped and pre-change resume checks and their disk-space requirements.

```bash
DECISION_CHECKPOINT=/models/decision-model DECISION_GPU_WORLD_SIZE=4 \
  python -m pytest -q tests/decision_model/test_native_checkpoint_gpu.py \
  -k "grouped_full or ddp_lora"
```
