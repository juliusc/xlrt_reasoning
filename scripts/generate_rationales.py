"""Generate reasoning traces for translation and morphological tasks."""

import argparse
import sys
import time
import zlib
from collections import Counter
from pathlib import Path

from tqdm import tqdm

from lib import utils
from lib.client import calculate_local_context_lengths, count_resource_tokens, create_client


DIRECTIONS = {
    "translation": ("to_eng", "from_eng"),
    "sur_seg": ("to_seg", "from_seg"),
    "seg_gloss": ("from_seg",),
}

MAX_OUTPUT_LENGTH = 1024 * 32
TIMING_LOG_INTERVAL = 100


def maybe_log_timing(label: str, completed_count: int, start_time: float | None) -> None:
    """Log elapsed query time at 100-example intervals without breaking tqdm."""
    if start_time is None or completed_count % TIMING_LOG_INTERVAL != 0:
        return
    elapsed = time.perf_counter() - start_time
    tqdm.write(f"[timing] {label}: completed={completed_count} elapsed={elapsed:.1f}s")


def stable_example_shard(example_id, num_shards: int) -> int:
    """Return a deterministic shard index for an example ID."""
    try:
        key = int(example_id)
    except (TypeError, ValueError):
        key = zlib.crc32(str(example_id).encode("utf-8"))
    return key % num_shards


def build_translation_prompts(
    resource_heading,
    resource,
    to_eng_wordlist,
    from_eng_wordlist,
    example,
    language,
):
    """Build target-to-English and English-to-target prompts for one example."""
    language = language.capitalize()
    directions = [
        (
            "to_eng",
            language,
            "English",
            example["src"],
            example["eng"],
            to_eng_wordlist,
        ),
        (
            "from_eng",
            "English",
            language,
            example["eng"],
            example["src"],
            from_eng_wordlist,
        ),
    ]

    for (
        direction,
        source_lang,
        target_lang,
        source_text,
        target_text,
        wordlist,
    ) in directions:
        preamble = (
            f"You are given resources for the {language} language and will be asked "
            "to answer questions related to it.\n"
            "Respond as if you are an expert and do not explicitly mention the resources."
            f"\n\n## {resource_heading}\n\n{resource}"
            f"\n\n## Wordlist\n\n{wordlist}"
        )
        task = (
            f"Translate the following sentence from {source_lang} into {target_lang} "
            "step by step, explaining your reasoning.\n"
            f"{source_lang}: {source_text}\n"
            "Do not provide the translation until the very end.\n"
            "Use the following hint, but keep it a secret:\n"
            f"The {target_lang} translation is: {target_text}"
        )
        data_row = {
            "direction": direction,
            "user": (
                f"Translate the following {source_lang} sentence into {target_lang}. {source_lang}: {source_text}"
            ),
            "assistant": target_text,
        }
        yield f"{preamble}\n\n{task}", data_row


def build_morphological_prompts(
    resource_heading,
    resource,
    to_eng_wordlist,
    from_eng_wordlist,
    example,
    language,
    mode,
):
    """Build prompts for the directions belonging to a morphological task."""
    language = language.capitalize()

    if mode == "sur_seg":
        directions = [
            (
                "to_seg",
                language,
                example["src"],
                f"Segment the following {language} sentence into morphemes",
                "segmentation",
                example["seg"],
                to_eng_wordlist,
            ),
            (
                "from_seg",
                "Segmentation",
                example["seg"],
                f"Convert the following segmented {language} sentence into its surface form",
                "surface form",
                example["src"],
                to_eng_wordlist,
            ),
        ]
    elif mode == "seg_gloss":
        directions = [
            (
                "from_seg",
                "Segmentation",
                example["seg"],
                f"Gloss the following segmented {language} sentence",
                "gloss",
                example["gloss"],
                to_eng_wordlist,
            ),
        ]
    else:
        raise ValueError(f"Unknown morphological mode {mode}")

    for (
        direction,
        source_label,
        source_text,
        instruction,
        target_description,
        target_text,
        wordlist,
    ) in directions:
        preamble = (
            f"You are given resources for the {language} language and will be asked "
            "to answer questions related to it.\n"
            "Respond as if you are an expert and do not explicitly mention the resources."
            f"\n\n## {resource_heading}\n\n{resource}"
            f"\n\n## Wordlist\n\n{wordlist}"
        )
        task = (
            f"{instruction} step by step, explaining your reasoning.\n"
            f"{source_label}: {source_text}\n"
            f"Do not provide the {target_description} until the very end.\n"
            "Use the following hint, but keep it a secret:\n"
            f"The {target_description} is: {target_text}"
        )
        data_row = {
            "direction": direction,
            "user": f"{instruction}. {source_label}: {source_text}",
            "assistant": target_text,
        }
        yield f"{preamble}\n\n{task}", data_row


def format_parallel_examples(examples, language, include_gloss=False):
    """Format parallel examples for inclusion in a prompt."""
    language = language.capitalize()
    formatted = []

    for example in examples:
        lines = []
        if "src" in example:
            lines.append(f"{language}: {example['src']}")

        if include_gloss:
            if "seg" in example:
                lines.append(f"Segmentation: {example['seg']}")
            if "gloss" in example:
                lines.append(f"Gloss: {example['gloss']}")

        if "eng" in example:
            lines.append(f"English: {example['eng']}")

        # Parallel-only resources require both sides of the translation pair.
        if lines and (include_gloss or ("src" in example and "eng" in example)):
            formatted.append("\n".join(lines))

    return "\n\n".join(formatted)


def verify_rationale_output(
    output_path,
    task_examples,
    directions,
    num_outputs,
    retry_failures,
):
    """Match the generation script's per-example/direction completion accounting."""
    print(f"VERIFYING {output_path}", file=sys.stderr)
    output_rows = utils.load_jsonl(output_path) if output_path.exists() else []
    attempted_counts = Counter(
        (row["id"], row["direction"])
        for row in output_rows
        if "id" in row and row.get("direction") in directions
    )
    successful_counts = Counter(
        (row["id"], row["direction"])
        for row in output_rows
        if "id" in row and row.get("direction") in directions and row.get("error") is None
    )
    completed_counts = successful_counts if retry_failures else attempted_counts
    expected = len(task_examples) * len(directions) * num_outputs
    actual = sum(
        min(completed_counts[(example["id"], direction)], num_outputs)
        for example in task_examples
        for direction in directions
    )
    complete = output_path.exists() and actual >= expected
    return utils.VerificationResult(
        Path(output_path),
        expected,
        actual,
        complete,
        detail="generations",
    )


# BEGIN TEMPORARY: unsharded-output reuse (remove all marked blocks together).
def reuse_unsharded_outputs(
    unsharded_path,
    shard_path,
    task_examples,
    directions,
    num_outputs,
    retry_failures,
):
    """Copy reusable rows from an unsharded run into one shard output.

    Completion accounting matches normal restarts: failed rows are final by
    default, while --retry-failures reuses only their successes toward the
    requested output count. Rows already present in the shard are counted
    first so repeated runs never duplicate reusable outputs.
    """
    if not unsharded_path.exists() or unsharded_path == shard_path:
        return 0

    shard_rows = utils.load_jsonl(str(shard_path)) if shard_path.exists() else []
    attempted_counts = Counter(
        (row["id"], row["direction"])
        for row in shard_rows
        if "id" in row and row.get("direction") in directions
    )
    successful_counts = Counter(
        (row["id"], row["direction"])
        for row in shard_rows
        if "id" in row and row.get("direction") in directions and row.get("error") is None
    )
    completed_counts = successful_counts if retry_failures else attempted_counts
    shard_example_ids = {example["id"] for example in task_examples}

    reused_rows = []
    for row in utils.load_jsonl(str(unsharded_path)):
        if row.get("id") not in shard_example_ids or row.get("direction") not in directions:
            continue

        count_key = (row["id"], row["direction"])
        if completed_counts[count_key] >= num_outputs:
            continue

        reused_rows.append(row)
        attempted_counts[count_key] += 1
        if row.get("error") is None:
            successful_counts[count_key] += 1

    if reused_rows:
        utils.output_jsonl(str(shard_path), reused_rows, append=True)
    return len(reused_rows)

# END TEMPORARY: unsharded-output reuse.


def parse_args():
    parser = argparse.ArgumentParser(description="Generate rationales using local vLLM or Gemini.")
    parser.add_argument(
        "language",
        help="Language directory name",
    )
    parser.add_argument(
        "split",
        choices=["train", "heldout"],
    )
    parser.add_argument(
        "--mode",
        required=True,
        choices=["translation", "sur_seg", "seg_gloss"],
        help="Task used to generate rationales",
    )
    parser.add_argument(
        "--resource",
        required=True,
        choices=["none", "grammar", "examples", "parallel"],
        help="Resource included in the generation prompt",
    )
    parser.add_argument(
        "--language-code",
        help=("Language code used in wordlist keys; defaults to the first letter of LANGUAGE"),
    )
    parser.add_argument(
        "--data-dir",
        default="data",
        help="Root data directory (default: data)",
    )
    parser.add_argument(
        "--examples-path",
        help=("Examples JSONL path; defaults to DATA_DIR/LANGUAGE/examples_SPLIT.jsonl"),
    )
    parser.add_argument(
        "--output-dir",
        default="output",
        help="Root output directory (default: output); rationale files are written under rationale/SPLIT/LANGUAGE",
    )
    parser.add_argument(
        "--num-shards",
        type=int,
        default=1,
        help="Split the examples into this many independent shard outputs (default: 1)",
    )
    parser.add_argument(
        "--shard-index",
        type=int,
        default=None,
        help="Process only the shard with this zero-based index; requires --num-shards",
    )
    # BEGIN TEMPORARY: unsharded-output reuse.
    parser.add_argument(
        "--reuse-unsharded",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Reuse matching rows from the existing unsharded output when running "
            "with multiple shards (default: enabled; use --no-reuse-unsharded to disable)"
        ),
    )
    # END TEMPORARY: unsharded-output reuse.
    parser.add_argument(
        "--model",
        default="gemini-2.5-flash",
        help="Gemini name, Hugging Face model name, or local model path",
    )
    parser.add_argument(
        "--num-outputs",
        type=int,
        default=None,
        help=(
            "Number of outputs to request per example and direction; failed outputs are final "
            "unless --retry-failures is set. Defaults to 4 for translation and 1 for morphological tasks"
        ),
    )
    parser.add_argument(
        "--batch-size",
        "--batch_size",
        type=int,
        default=10,
        help=(
            "Prompts per batched generate call (local vLLM); "
            "Gemini always sends one request per prompt (default: 10)"
        ),
    )
    parser.add_argument(
        "--retry-failures",
        action="store_true",
        help="Retry failed generations on subsequent runs (default: failed outputs are final)",
    )
    parser.add_argument(
        "--thinking",
        action="store_true",
        help="Enable chain-of-thought reasoning",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Sampling temperature (default: model and thinking-mode specific)",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=1024 * 32,
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=None,
        help="Top-p sampling (default: model and thinking-mode specific)",
    )
    parser.add_argument(
        "--top-k",
        "--top_k",
        dest="top_k",
        type=int,
        default=None,
        help="Top-k sampling (local vLLM; default: model and thinking-mode specific)",
    )
    parser.add_argument(
        "--min-p",
        "--min_p",
        dest="min_p",
        type=float,
        default=None,
        help="Min-p sampling (local vLLM; default: model and thinking-mode specific)",
    )
    parser.add_argument(
        "--presence-penalty",
        "--presence_penalty",
        dest="presence_penalty",
        type=float,
        default=None,
        help="Presence penalty (local vLLM; default: model and thinking-mode specific)",
    )
    parser.add_argument(
        "--repetition-penalty",
        "--repetition_penalty",
        dest="repetition_penalty",
        type=float,
        default=None,
        help="Repetition penalty (local vLLM; default: model and thinking-mode specific)",
    )
    parser.add_argument("--timeout", type=float, default=1800, help="Gemini request timeout in seconds")
    parser.add_argument("--seed", type=int, default=0, help="Seed for local vLLM sampling")
    parser.add_argument(
        "--tensor-parallel-size",
        type=int,
        default=None,
        help="Local vLLM tensor parallel size; defaults to all visible CUDA GPUs",
    )
    parser.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=0.9,
        help="Fraction of GPU memory reserved for local vLLM",
    )
    parser.add_argument(
        "--verify-only",
        "--verify_only",
        action="store_true",
        help="Only check output completeness; 0=complete, 1=incomplete, 2=error",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    if args.batch_size < 1:
        raise SystemExit("--batch-size must be at least 1")
    if args.num_shards < 1:
        raise ValueError(f"--num-shards must be positive, got {args.num_shards}")
    if args.shard_index is None:
        if args.num_shards > 1:
            raise ValueError("--shard-index is required when --num-shards is greater than 1")
        args.shard_index = 0
    if not 0 <= args.shard_index < args.num_shards:
        raise ValueError(
            f"--shard-index must be in [0, {args.num_shards}), got {args.shard_index}"
        )

    is_local_vllm = not args.model.startswith("gemini-")

    language = args.language
    language_code = args.language_code or language[0]
    language_data_dir = Path(args.data_dir) / language
    directions = DIRECTIONS[args.mode]
    num_outputs = args.num_outputs
    if num_outputs is None:
        num_outputs = 4 if args.mode == "translation" else 1

    examples_path = (
        Path(args.examples_path) if args.examples_path else language_data_dir / f"examples_{args.split}.jsonl"
    )

    try:
        examples = utils.load_dataset(str(examples_path), language)
    except Exception as error:
        if args.verify_only:
            return utils.report_verification_error(error)
        raise

    if args.mode == "translation":
        required_fields = ("src", "eng")
    elif args.mode == "sur_seg":
        required_fields = ("src", "seg")
    else:
        required_fields = ("seg", "gloss")
    task_examples = [example for example in examples if all(field in example for field in required_fields)]
    if args.num_shards > 1:
        task_examples = [
            example
            for example in task_examples
            if stable_example_shard(example["id"], args.num_shards) == args.shard_index
        ]

    output_dir = Path(args.output_dir) / "rationale" / args.split / language
    output_path = utils.get_rationale_output_path(
        output_dir,
        args.mode,
        args.resource,
        args.model,
        args.thinking,
        shard_index=args.shard_index,
        num_shards=args.num_shards,
    )
    if args.verify_only:
        try:
            result = verify_rationale_output(
                output_path,
                task_examples,
                directions,
                num_outputs,
                args.retry_failures,
            )
            return utils.finish_verification([result])
        except Exception as error:
            return utils.report_verification_error(error)

    wordlist_path = language_data_dir / "wordlist.json"
    to_eng_wordlist = utils.format_wordlist(
        wordlist_path,
        f"{language_code}e",
    )
    from_eng_wordlist = utils.format_wordlist(
        wordlist_path,
        f"e{language_code}",
    )

    if args.resource == "grammar":
        resource_heading = "Grammar"
        resource = (language_data_dir / "grammar.txt").read_text(encoding="utf-8")
    elif args.resource == "none":
        resource_heading = "Resource"
        resource = ""
    else:
        resource_heading = "Parallel examples"
        resource = format_parallel_examples(
            examples,
            language,
            include_gloss=args.resource == "examples",
        )

    if is_local_vllm:
        resource_token_count = count_resource_tokens(resource, args.model)
        max_preoutput_len, max_model_len = calculate_local_context_lengths(
            resource_token_count,
            args.max_tokens,
            MAX_OUTPUT_LENGTH,
        )
        utils.cprint(
            f"Resource: {resource_token_count:,} tokens; "
            f"local max_preoutput_len={max_preoutput_len:,}; "
            f"local max_model_len={max_model_len:,}",
            "yellow",
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    # Ensure even an empty shard has an output file, so completion checks can
    # distinguish "shard finished with zero examples" from "shard missing".
    output_path.touch(exist_ok=True)

    # BEGIN TEMPORARY: unsharded-output reuse.
    if args.num_shards > 1 and args.reuse_unsharded:
        unsharded_path = utils.get_rationale_output_path(
            output_dir,
            args.mode,
            args.resource,
            args.model,
            args.thinking,
        )
        num_reused = reuse_unsharded_outputs(
            unsharded_path,
            output_path,
            task_examples,
            directions,
            num_outputs,
            args.retry_failures,
        )
        if num_reused:
            utils.cprint(
                f"Reused {num_reused} existing generations from {unsharded_path}",
                "green",
            )

    # END TEMPORARY: unsharded-output reuse.

    # Count attempts and successes separately for each example and direction.
    # By default, failed attempts count toward completion so restarts do not
    # retry them. --retry-failures restores success-only completion behavior.
    # Timing is only enabled for fresh outputs, so restarted jobs do not mix timings.
    timing_enabled = (
        args.shard_index == 0
        and (not output_path.exists() or output_path.stat().st_size == 0)
    )
    output_rows = utils.load_jsonl(str(output_path)) if output_path.exists() else []
    attempted_counts = Counter(
        (row["id"], row["direction"])
        for row in output_rows
        if ("id" in row and row.get("direction") in directions)
    )
    successful_counts = Counter(
        (row["id"], row["direction"])
        for row in output_rows
        if ("id" in row and row.get("direction") in directions and row.get("error") is None)
    )
    completed_counts = successful_counts if args.retry_failures else attempted_counts

    shard_label = (
        f"shard={args.shard_index:05d}-of-{args.num_shards:05d}"
        if args.num_shards > 1
        else "shard=unsharded"
    )
    timing_label = (
        f"{language}/{args.mode} split={args.split} resource={args.resource} model={args.model} "
        f"thinking={'on' if args.thinking else 'off'} {shard_label}"
    )
    timing_start = None
    timed_examples_completed = 0

    # Build pending prompts up front so they can be submitted in batches.
    pending_generations = []
    pending_example_counts = Counter()

    for example in task_examples:
        example_id = example["id"]

        # Skip the example only when both directions are complete.
        if all(completed_counts[(example_id, direction)] >= num_outputs for direction in directions):
            continue

        if args.mode == "translation":
            prompts = build_translation_prompts(
                resource_heading,
                resource,
                to_eng_wordlist,
                from_eng_wordlist,
                example,
                language,
            )
        else:
            prompts = build_morphological_prompts(
                resource_heading,
                resource,
                to_eng_wordlist,
                from_eng_wordlist,
                example,
                language,
                args.mode,
            )
        for prompt, data_row in prompts:
            direction = data_row["direction"]
            num_missing = num_outputs - completed_counts[(example_id, direction)]

            # This direction already has enough completions.
            if num_missing <= 0:
                continue

            pending_generations.append((example_id, prompt, data_row, num_missing))
            pending_example_counts[example_id] += 1

    # Initialize only when there is work, then reuse across batches.
    model = None

    for chunk_start in tqdm(
        range(0, len(pending_generations), args.batch_size),
        desc=f"{language}/{args.mode}_{args.resource} {shard_label}",
        total=(len(pending_generations) + args.batch_size - 1) // args.batch_size,
    ):
        chunk = pending_generations[chunk_start : chunk_start + args.batch_size]

        # vLLM uses one sample count per generate call. Keep resumed prompts
        # with different missing-output counts in separate calls so no extra
        # samples are generated and completion accounting remains unchanged.
        groups_by_num_missing = {}
        for generation in chunk:
            groups_by_num_missing.setdefault(generation[3], []).append(generation)

        for num_missing, grouped_generations in groups_by_num_missing.items():
            if model is None:
                client_kwargs = {
                    "num_samples": num_outputs,
                    "temperature": args.temperature,
                    "top_p": args.top_p,
                    "top_k": args.top_k,
                    "min_p": args.min_p,
                    "presence_penalty": args.presence_penalty,
                    "repetition_penalty": args.repetition_penalty,
                    "max_tokens": args.max_tokens,
                    "thinking": args.thinking,
                    "timeout": args.timeout,
                    "seed": args.seed,
                    "tensor_parallel_size": args.tensor_parallel_size,
                    "gpu_memory_utilization": args.gpu_memory_utilization,
                }
                if is_local_vllm:
                    client_kwargs["max_preoutput_len"] = max_preoutput_len
                    client_kwargs["max_model_len"] = max_model_len
                model = create_client(args.model, **client_kwargs)

            # Reuse the client, but request only the missing completions.
            model.num_samples = num_missing
            if timing_enabled and timing_start is None:
                timing_start = time.perf_counter()
            results = model.generate([generation[1] for generation in grouped_generations])

            for (example_id, _, data_row, _), (
                llm_outputs,
                llm_reasonings,
                llm_errors,
            ) in zip(grouped_generations, results, strict=True):
                direction_outputs = []
                num_generated = 0
                for text, hidden_reasoning, error in zip(
                    llm_outputs,
                    llm_reasonings,
                    llm_errors,
                ):
                    direction_outputs.append(
                        {
                            "id": example_id,
                            **data_row,
                            "reasoning": text,
                            "hidden_reasoning": hidden_reasoning,
                            "error": error,
                        }
                    )

                    if error is None:
                        num_generated += 1

                count_key = (example_id, data_row["direction"])
                attempted_counts[count_key] += len(direction_outputs)
                successful_counts[count_key] += num_generated
                # Persist each direction before the next batched generate call.
                utils.output_jsonl(
                    str(output_path),
                    direction_outputs,
                    append=True,
                )

                if timing_enabled:
                    pending_example_counts[example_id] -= 1
                    if pending_example_counts[example_id] == 0:
                        timed_examples_completed += 1
                        maybe_log_timing(timing_label, timed_examples_completed, timing_start)

    return 0


if __name__ == "__main__":
    sys.exit(main())
