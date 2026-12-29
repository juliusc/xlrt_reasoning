"""Fine-tune a model on translation / morphology / dictionary tasks.

Multi-GPU training is supported: launch with

    torchrun --nproc_per_node=<N> scripts/train.py <language> [options]

or with `accelerate launch`. Each process loads its own copy of the model;
the HF Trainer handles DDP gradient synchronization.
"""

import argparse
import os
import re
import sys
from dataclasses import replace
from pathlib import Path

from lib import utils
from lib.data import (
    DatasetConfig,
    get_dict_task_rows,
    load_json,
    load_morph_rows,
    load_translation_rows,
)
from lib.utils import cprint

MODEL_NAME = "unsloth/Qwen3.5-9B"
MAX_SEQ_LENGTH = 100000


def is_main_process() -> bool:
    return int(os.environ.get("RANK", 0)) == 0


def log(text: str) -> None:
    if is_main_process():
        cprint(text, "green")


def find_latest_checkpoint(output_dir: Path):
    """Return the checkpoint-* directory with the highest step, or None."""
    candidates = []
    for path in output_dir.glob("checkpoint-*"):
        match = re.match(r"checkpoint-(\d+)$", path.name)
        if match and path.is_dir():
            candidates.append((int(match.group(1)), path))
    if not candidates:
        return None
    return max(candidates)[1]


def boolean_value(value: str) -> bool:
    """Parse an explicit true/false command-line value."""
    normalized = value.strip().lower()
    if normalized == "true":
        return True
    if normalized == "false":
        return False
    raise argparse.ArgumentTypeError(f"expected true or false, got {value!r}")


def parse_args():
    parser = argparse.ArgumentParser(description="Fine-tune on translation/morph/dict tasks")
    parser.add_argument("language", help="Language")
    parser.add_argument("--translation_resource", default="none",
                        choices=["none", "grammar", "examples", "parallel"],
                        help="Contextual resource for translation rationales; 'none' means "
                             "the rationale was generated without a contextual resource")
    parser.add_argument("--translation_reasoning", required=True,
                        choices=["yes", "no", "both"],
                        help="Reasoning traces for translation rows; required")
    parser.add_argument("--morphology_task", default="none",
                        choices=["none", "sur_seg", "all"],
                        help="Morphology task: 'none' disables morphology, 'sur_seg' uses "
                             "surface segmentation, and 'all' uses sur_seg + seg_gloss")
    parser.add_argument("--morphology_resource", default="none",
                        choices=["none", "grammar", "examples", "parallel"],
                        help="Contextual resource for morphology rationales; 'none' means "
                             "the rationale was generated without a contextual resource")
    parser.add_argument("--morphology_reasoning", default="none",
                        choices=["yes", "no", "both"],
                        help="Reasoning traces for morphology rows; required when "
                             "--morphology_task is not 'none'")
    parser.add_argument("--add_dict", type=boolean_value, default=False, metavar="{true,false}",
                        help="Add the auxiliary dictionary task (default: false)")
    parser.add_argument("--num_translation_rationales", type=int, default=4,
                        help="Only take the first n rationales of each source")
    parser.add_argument("--num_train_epochs", type=int, default=8, help="Number of epochs")
    parser.add_argument("--work_dir", default="output",
                        help="Working directory for this run: rationale inputs are read "
                             "from <work_dir>/rationale/<language>, and model outputs are written "
                             "to <work_dir>/model/<language>/<run-hash-prefix>")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    parser.add_argument("--rationale_model", default="Qwen3.5-9B",
                        help="Model whose rationale files to load (matches the model slug "
                             "in the rationale filenames)")
    parser.add_argument("--data_dir", default="data", help="Data directory")
    parser.add_argument("--debug", action="store_true", help="Run one step only")
    parser.add_argument(
        "--verify-only",
        "--verify_only",
        action="store_true",
        help="Only check trainer state; 0=complete, 1=incomplete, 2=error",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    config = DatasetConfig(
        language=args.language,
        data_dir=args.data_dir,
        rationale_dir=str(Path(args.work_dir) / "rationale"),
        rationale_model=args.rationale_model,
        use_translation=args.translation_resource,
        translation_reasoning=args.translation_reasoning,
        use_morph=args.morphology_task,
        morph_resource=args.morphology_resource,
        morph_reasoning=args.morphology_reasoning,
        use_dict=args.add_dict,
        num_rationales=args.num_translation_rationales,
        seed=args.seed,
    )
    try:
        config.validate()
    except Exception as error:
        if args.verify_only:
            return utils.report_verification_error(error)
        raise

    work_dir = Path(args.work_dir)
    num_train_epochs = 1 if args.debug else args.num_train_epochs
    try:
        output_dir, run_id, run_hash = utils.resolve_training_run_directory(
            config,
            work_dir,
            MODEL_NAME,
            args.num_train_epochs,
            args.debug,
            create=not args.verify_only,
        )
        if args.verify_only:
            result = utils.verify_training_run(output_dir, num_train_epochs)
            return utils.finish_verification([result])
    except Exception as error:
        if args.verify_only:
            return utils.report_verification_error(error)
        raise

    # Heavy training imports are unnecessary for lightweight verification.
    import numpy as np
    import torch
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer
    from unsloth import FastLanguageModel

    if is_main_process():
        import yaml
        with open(output_dir / "dataset_config.yaml", "w") as f:
            yaml.safe_dump(
                {
                    "run_id": run_id,
                    "run_hash": run_hash,
                    "model_name": MODEL_NAME,
                    "num_train_epochs": num_train_epochs,
                    "debug": args.debug,
                    "config": config.to_dict(),
                },
                f, sort_keys=False, default_flow_style=False,
            )

    world_size = int(os.environ.get("WORLD_SIZE", 1))
    log(f"World size: {world_size} | output_dir: {output_dir}")
    if world_size == 1 and torch.cuda.device_count() > 1:
        log(f"Detected {torch.cuda.device_count()} GPUs but world_size=1. "
            f"For multi-GPU training use: torchrun --nproc_per_node={torch.cuda.device_count()} ...")

    model, processor = FastLanguageModel.from_pretrained(
        model_name=MODEL_NAME,
        max_seq_length=MAX_SEQ_LENGTH,
        dtype=None,
        load_in_4bit=True,
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=16,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        lora_alpha=16,
        lora_dropout=0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=0,
    )
    tokenizer = processor.tokenizer

    # ---------------------------
    # Training rows (via lib/data.py utilities)
    # ---------------------------
    loaded_files = []
    train_rows = []

    train_rows += load_translation_rows(config, tokenizer, "train", loaded_files)
    log(f"Training rows after adding translation rationales: {len(train_rows)}")

    if config.use_morph != "none":
        train_rows += load_morph_rows(config, tokenizer, "train", loaded_files)
        log(f"Training rows after adding morph rows: {len(train_rows)}")

    if config.use_dict:
        wordlist_data = load_json(Path(config.data_dir) / args.language / "wordlist.json")
        dict_rows = get_dict_task_rows(args.language, tokenizer, wordlist_data)
        train_rows += dict_rows
        log(f"Training rows after adding dict task: {len(train_rows)}")

    # ---------------------------
    # Held-out set: translation tasks only (never morphology or dict).
    # Rows carry reasoning traces iff translation_reasoning is yes/both.
    # ---------------------------
    heldout_config = replace(
        config,
        translation_reasoning=(
            "yes" if config.translation_reasoning in ("yes", "both")
            else config.translation_reasoning
        ),
    )
    heldout_rows = load_translation_rows(heldout_config, tokenizer, "heldout", loaded_files)
    log(f"Held-out rows (translation only): {len(heldout_rows)}")

    np.random.seed(args.seed)
    np.random.shuffle(train_rows)

    train_ds = Dataset.from_list(train_rows)
    validation_ds = Dataset.from_list(heldout_rows) if heldout_rows else None

    epochs = 1 if args.debug else args.num_train_epochs

    sft_args = SFTConfig(
        packing=True,
        max_length=4096,
        dataset_num_proc=2,
        max_grad_norm=1.0,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=1,
        warmup_steps=100,
        num_train_epochs=epochs,
        learning_rate=1e-4,
        fp16=not torch.cuda.is_bf16_supported(),
        bf16=torch.cuda.is_bf16_supported(),
        logging_steps=10,
        optim="paged_adamw_8bit",
        weight_decay=0.01,
        lr_scheduler_type="linear",
        seed=args.seed,
        output_dir=str(output_dir),
        save_strategy="epoch",
        save_total_limit=min(8, epochs),
        report_to="none",
        eval_strategy="epoch" if validation_ds is not None else "no",
    )

    trainer = SFTTrainer(
        model=model,
        processing_class=processor,
        train_dataset=train_ds,
        eval_dataset=validation_ds,
        args=sft_args,
    )

    # Intelligent resume: pick up from the latest checkpoint-* in output_dir.
    resume_from = find_latest_checkpoint(output_dir)
    if resume_from is not None:
        log(f"Resuming from checkpoint: {resume_from}")
    else:
        log("No checkpoint found; starting fresh")

    trainer.train(resume_from_checkpoint=resume_from)

    if is_main_process():
        trainer.save_model(str(output_dir / "final"))

    return 0


if __name__ == "__main__":
    sys.exit(main())
