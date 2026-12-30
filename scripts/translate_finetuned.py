"""Generate translations with every fine-tuned LoRA adapter in a model directory.

Run from the repository root with the same configuration arguments as train.py:

    pixi run -e inference python scripts/translate_finetuned.py kalamang \
        --translation_resource grammar --translation_reasoning yes

The hashed training-run directory is resolved with lib.utils.resolve_training_run_directory.
The base model is loaded once. Only ``checkpoint-*`` adapters are evaluated, in
numeric order; ``final/`` is ignored because it duplicates the latest checkpoint.
Thinking modes follow the requested translation_reasoning setting. Every output is
generated with both greedy and random sampling, recorded in the filename.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Sequence

from tqdm import tqdm

from lib import utils
from lib.data import DatasetConfig
from lib.vllm import LocalVLLM


MODEL_NAME = "unsloth/Qwen3.5-9B"

VALID_REASONING_SETTINGS = {
    "yes": (True,),
    "no": (False,),
    "both": (True, False),
}


def boolean_value(value: str) -> bool:
    """Parse an explicit true/false command-line value."""
    normalized = value.strip().lower()
    if normalized == "true":
        return True
    if normalized == "false":
        return False
    raise argparse.ArgumentTypeError(f"expected true or false, got {value!r}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Translate held-out/test examples with all fine-tuned LoRA checkpoints"
    )

    # Run-identity arguments: keep these in sync with scripts/train.py.
    parser.add_argument("language", help="Language")
    parser.add_argument(
        "--translation_resource",
        default="none",
        choices=["none", "grammar", "examples", "parallel"],
        help="Translation resource used for training",
    )
    parser.add_argument(
        "--translation_reasoning",
        required=True,
        choices=["yes", "no", "both"],
        help="Reasoning traces used for translation rows",
    )
    parser.add_argument(
        "--morphology_task",
        default="none",
        choices=["none", "sur_seg", "all"],
        help="Morphology task used for training",
    )
    parser.add_argument(
        "--morphology_resource",
        default="none",
        choices=["none", "grammar", "examples", "parallel"],
        help="Contextual resource used for morphology rationales",
    )
    parser.add_argument(
        "--morphology_reasoning",
        default="none",
        choices=["yes", "no", "both"],
        help="Reasoning traces used for morphology rows",
    )
    parser.add_argument(
        "--add_dict",
        type=boolean_value,
        default=False,
        metavar="{true,false}",
        help="Training included the dictionary task (default: false)",
    )
    parser.add_argument("--num_translation_rationales", type=int, default=4)
    parser.add_argument("--num_train_epochs", type=int, default=8)
    parser.add_argument("--work_dir", default="output", help="Training working directory")
    parser.add_argument("--seed", type=int, default=0, help="Training and generation seed")
    parser.add_argument("--rationale_model", default="Qwen3.5-9B")
    parser.add_argument("--data_dir", "--data-dir", default="data", help="Data directory")
    parser.add_argument("--debug", action="store_true", help="Match a debug training run")

    # Generation-only arguments are not part of the training-run hash.
    parser.add_argument(
        "--splits",
        default="heldout,test",
        help="Comma-separated data splits to generate: heldout and/or test",
    )
    parser.add_argument(
        "--output-dir",
        "--output_dir",
        type=Path,
        default=None,
        help=(
            "Output root. Defaults to --work-dir. Files are written under "
            "translation_finetuned/SPLIT/LANGUAGE/LANGPAIR and are compatible "
            "with scripts/evaluate.py."
        ),
    )
    parser.add_argument("--batch-size", "--batch_size", type=int, default=16)
    parser.add_argument("--max-tokens", "--max_tokens", type=int, default=2048)
    parser.add_argument(
        "--num-outputs",
        "--num_outputs",
        type=int,
        default=3,
        help="Outputs per example for random sampling; greedy always uses one",
    )
    parser.add_argument("--temperature", type=float, default=1.0, help="Random sampling temperature")
    parser.add_argument("--top-p", "--top_p", type=float, default=0.95)
    parser.add_argument("--top-k", "--top_k", type=int, default=20)
    parser.add_argument("--min-p", "--min_p", type=float, default=0.0)
    parser.add_argument("--presence-penalty", "--presence_penalty", type=float, default=1.5)
    parser.add_argument("--repetition-penalty", "--repetition_penalty", type=float, default=1.0)
    parser.add_argument("--max-model-len", "--max_model_len", type=int, default=200_000)
    parser.add_argument(
        "--tensor-parallel-size",
        "--tensor_parallel_size",
        type=int,
        default=None,
        help="Defaults to all visible CUDA GPUs",
    )
    parser.add_argument(
        "--gpu-memory-utilization",
        "--gpu_memory_utilization",
        type=float,
        default=0.9,
    )
    parser.add_argument(
        "--verify-only",
        "--verify_only",
        action="store_true",
        help="Only check output completeness; 0=complete, 1=incomplete, 2=error",
    )
    return parser.parse_args()


def parse_splits(value: str) -> list[str]:
    splits = list(dict.fromkeys(part.strip() for part in value.split(",") if part.strip()))
    invalid = [split for split in splits if split not in {"heldout", "test"}]
    if not splits or invalid:
        raise ValueError(f"--splits must contain only heldout and/or test; got {value!r}")
    return splits


def sampling_settings(args: argparse.Namespace) -> list[tuple[str, int, dict[str, Any]]]:
    """Return the two evaluation settings, with one output for greedy decoding."""
    greedy = {
        "temperature": 0.0,
        "top_p": 1.0,
        "top_k": args.top_k,
        "min_p": 0.0,
        "presence_penalty": 0.0,
        "repetition_penalty": 1.0,
    }
    random_sampling = {
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "min_p": args.min_p,
        "presence_penalty": args.presence_penalty,
        "repetition_penalty": args.repetition_penalty,
    }
    return [("greedy", 1, greedy), ("random", args.num_outputs, random_sampling)]


def resolve_model_dir(
    args: argparse.Namespace,
    config: DatasetConfig,
    *,
    create: bool = True,
) -> Path:
    """Resolve the training run with the shared directory-hashing helper."""
    model_dir, _, _ = utils.resolve_training_run_directory(
        config,
        args.work_dir,
        MODEL_NAME,
        args.num_train_epochs,
        args.debug,
        create=create,
    )
    return model_dir.resolve()


def discover_checkpoints(model_dir: Path) -> list[Path]:
    """Find checkpoint-* adapters in numeric order, deliberately ignoring final/."""
    if not model_dir.is_dir():
        raise FileNotFoundError(f"Model directory does not exist: {model_dir}")

    checkpoints: list[tuple[int, Path]] = []
    for path in model_dir.iterdir():
        match = re.fullmatch(r"checkpoint-(\d+)", path.name)
        if match and path.is_dir():
            if not (path / "adapter_config.json").is_file():
                raise FileNotFoundError(f"Checkpoint has no adapter_config.json: {path}")
            checkpoints.append((int(match.group(1)), path))

    ordered = [path for _, path in sorted(checkpoints)]
    if not ordered:
        raise FileNotFoundError(
            f"No LoRA checkpoints found in {model_dir}; expected checkpoint-* directories"
        )
    return ordered


def load_adapter_configs(checkpoints: Sequence[Path]) -> tuple[str, int]:
    """Validate that adapters share a base model and find the required LoRA rank."""
    base_models: set[str] = set()
    ranks: list[int] = []
    for checkpoint in checkpoints:
        with (checkpoint / "adapter_config.json").open(encoding="utf-8") as handle:
            config = json.load(handle)
        base_model = config.get("base_model_name_or_path")
        if not base_model:
            raise ValueError(f"No base_model_name_or_path in {checkpoint / 'adapter_config.json'}")
        if "r" not in config:
            raise ValueError(f"No LoRA rank 'r' in {checkpoint / 'adapter_config.json'}")
        base_models.add(base_model)
        ranks.append(int(config["r"]))

    if len(base_models) != 1:
        raise ValueError(
            "All checkpoints must use the same base model; found: "
            + ", ".join(sorted(base_models))
        )
    return base_models.pop(), max(64, max(ranks))


def build_messages(src_lang: str, tgt_lang: str, src_text: str) -> list[dict[str, Any]]:
    """Match the prompt and empty system message used by scripts/train.py."""
    return [
        {"role": "system", "content": ""},
        {
            "role": "user",
            "content": (
                f"Translate the following {src_lang} sentence into {tgt_lang}. "
                f"{src_lang}: {src_text}"
            ),
        },
    ]


def generate_pending(
    client: LocalVLLM,
    examples: Sequence[dict[str, Any]],
    output_path: Path,
    src_lang: str,
    tgt_lang: str,
    thinking: bool,
    lora_request: Any,
    batch_size: int,
    num_samples: int,
    sampling_kwargs: dict[str, Any],
) -> None:
    """Generate missing IDs and append batches so interrupted runs can resume."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.touch(exist_ok=True)
    completed_ids = {row["id"] for row in utils.load_jsonl(output_path)} if output_path.exists() else set()
    pending = [example for example in examples if example["id"] not in completed_ids]
    if not pending:
        print(f"Skipping complete output: {output_path}")
        return

    for start in tqdm(
        range(0, len(pending), batch_size),
        desc=f"{output_path.parent.name}/{output_path.stem}",
        total=(len(pending) + batch_size - 1) // batch_size,
    ):
        chunk = pending[start : start + batch_size]
        messages = [build_messages(src_lang, tgt_lang, example["src"]) for example in chunk]
        results = client.generate(
            messages,
            thinking,
            lora_request=lora_request,
            num_samples=num_samples,
            sampling_kwargs=sampling_kwargs,
        )
        rows = [
            {
                "id": example["id"],
                "src": example["src"],
                "translations": translations,
                "reasonings": reasonings,
                "errors": errors,
            }
            for example, (translations, reasonings, errors) in zip(chunk, results, strict=True)
        ]
        utils.output_jsonl(output_path, rows, append=True)


def main() -> int:
    args = parse_args()
    if args.batch_size < 1:
        raise SystemExit("--batch-size must be at least 1")
    if args.max_tokens < 1:
        raise SystemExit("--max-tokens must be at least 1")
    if args.num_outputs < 1:
        raise SystemExit("--num-outputs must be at least 1")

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
        model_dir = resolve_model_dir(args, config, create=not args.verify_only)
        splits = parse_splits(args.splits)
    except Exception as error:
        if args.verify_only:
            return utils.report_verification_error(error)
        raise
    if args.verify_only and not model_dir.is_dir():
        print(f"INCOMPLETE: Model directory does not exist: {model_dir}", file=sys.stderr)
        return 1

    resource = config.use_translation
    thinking_modes = VALID_REASONING_SETTINGS[config.translation_reasoning]
    try:
        checkpoints = discover_checkpoints(model_dir)
    except FileNotFoundError as error:
        if args.verify_only:
            print(f"INCOMPLETE: {error}", file=sys.stderr)
            return 1
        raise
    except Exception as error:
        if args.verify_only:
            return utils.report_verification_error(error)
        raise

    output_base = (
        args.output_dir.expanduser().resolve()
        if args.output_dir is not None
        else Path(args.work_dir).expanduser().resolve()
    )
    output_root = output_base / "translation_finetuned"
    data_dir = Path(args.data_dir) / args.language

    if args.verify_only:
        try:
            results = []
            for checkpoint in checkpoints:
                for split in splits:
                    raw_examples = utils.load_dataset(
                        data_dir / f"examples_{split}.jsonl", args.language
                    )
                    for langpair in utils.get_langpairs(args.language):
                        examples = utils.prepare_examples_for_translation(raw_examples, langpair)
                        expected_ids = [example["id"] for example in examples]
                        for thinking in thinking_modes:
                            for sampling, _, _ in sampling_settings(args):
                                output_path = utils.get_finetuned_output_path(
                                    output_root,
                                    split,
                                    args.language,
                                    langpair,
                                    model_dir,
                                    checkpoint,
                                    resource,
                                    thinking,
                                    sampling,
                                )
                                results.append(utils.verify_jsonl_ids(output_path, expected_ids))
            return utils.finish_verification(results)
        except Exception as error:
            return utils.report_verification_error(error)

    base_model, max_lora_rank = load_adapter_configs(checkpoints)
    mode_description = ", ".join("thinking" if thinking else "no thinking" for thinking in thinking_modes)
    print(f"Resolved model directory: {model_dir}")
    print(f"Dataset config: resource={resource}; evaluating {mode_description}")
    print(f"Base model: {base_model}")
    print("Adapters: " + ", ".join(checkpoint.name for checkpoint in checkpoints))
    print(f"Output root: {output_root}")

    # LocalVLLM initializes one base-model engine. Each request below swaps only
    # the lightweight adapter; checkpoints are never used to reload the base LLM.
    client = LocalVLLM(
        base_model,
        num_samples=args.num_outputs,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        min_p=args.min_p,
        presence_penalty=args.presence_penalty,
        repetition_penalty=args.repetition_penalty,
        max_tokens=args.max_tokens,
        max_model_len=args.max_model_len,
        seed=args.seed,
        tensor_parallel_size=args.tensor_parallel_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
        enable_lora=True,
        max_lora_rank=max_lora_rank,
    )

    from vllm.lora.request import LoRARequest

    examples_by_split = {
        split: utils.load_dataset(data_dir / f"examples_{split}.jsonl", args.language)
        for split in splits
    }

    # Keep the adapter fixed for all of its work to avoid unnecessary LoRA swaps.
    for lora_id, checkpoint in enumerate(checkpoints, start=1):
        lora_request = LoRARequest(checkpoint.name, lora_id, str(checkpoint))
        for split in splits:
            raw_examples = examples_by_split[split]
            for langpair in utils.get_langpairs(args.language):
                examples = utils.prepare_examples_for_translation(raw_examples, langpair)
                src_lang, tgt_lang = utils.get_langs_from_langpair(langpair)
                for thinking in thinking_modes:
                    for sampling, num_samples, sampling_kwargs in sampling_settings(args):
                        output_path = utils.get_finetuned_output_path(
                            output_root,
                            split,
                            args.language,
                            langpair,
                            model_dir,
                            checkpoint,
                            resource,
                            thinking,
                            sampling,
                        )
                        generate_pending(
                            client,
                            examples,
                            output_path,
                            src_lang,
                            tgt_lang,
                            thinking,
                            lora_request,
                            args.batch_size,
                            num_samples,
                            sampling_kwargs,
                        )

    return 0


if __name__ == "__main__":
    sys.exit(main())
