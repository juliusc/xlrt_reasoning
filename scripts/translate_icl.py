import argparse
import time
from pathlib import Path

from lib import utils
from lib.client import DEFAULT_MAX_MODEL_LEN, DEFAULT_MAX_PREOUTPUT_LEN, create_client
from tqdm import tqdm


PROMPT_TOKEN_HEADROOM = 4096
TIMING_LOG_INTERVAL = 100


def maybe_log_timing(label: str, completed_count: int, start_time: float | None) -> None:
    """Log elapsed query time at 100-example intervals without breaking tqdm."""
    if start_time is None or completed_count % TIMING_LOG_INTERVAL != 0:
        return
    elapsed = time.perf_counter() - start_time
    tqdm.write(f"[timing] {label}: completed={completed_count} elapsed={elapsed:.1f}s")


def count_resource_tokens(resource: str, model_name: str) -> int:
    """Tokenize the resource without initializing the full vLLM engine."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    return len(tokenizer.encode(resource, add_special_tokens=False))


def build_prompt(
    src_lang: str,
    tgt_lang: str,
    src_text: str,
    resource: str | None = None,
    wordlist: str | None = None,
) -> str:
    parts = [resource]

    if wordlist:
        parts.append(f"## Vocabulary / Wordlist\n\n{wordlist}")

    parts.append(
        "## Translation Task\n\n"
        f"Translate the following sentence from {src_lang} into {tgt_lang}. "
        "Output only the translation, nothing else.\n\n"
        f"Sentence: {src_text}"
    )

    return "\n\n".join(parts)


def build_output_path(
    output_dir: str | Path,
    language: str,
    language_pair: str,
    model: str,
    resource: str,
    thinking: bool,
) -> Path:
    model_name = model.rstrip("/").split("/")[-1]
    if model_name.lower().startswith("qwen"):
        model_str = "qwen"
    elif model.startswith("gemini"):
        model_str = "gemini"
    else:
        model_str = model_name.lower().replace(".", "_").replace("-", "_")

    output_subdir = Path(output_dir) / language / language_pair
    thinking_str = "thinking" if thinking else "nothinking"
    filename = f"{model_str}_{resource}_{thinking_str}.jsonl"
    return output_subdir / filename


def main():
    parser = argparse.ArgumentParser(description="Translate sentences using local vLLM or Gemini")
    parser.add_argument("language", help="kalamang, fwe, or moloko")
    parser.add_argument("resource", help="'grammar', 'examples', 'parallel', or 'none'")
    parser.add_argument(
        "--output-dir",
        "--output_dir",
        type=str,
        default="output",
        help="Root output directory (default: output); ICL files are written under icl/LANGUAGE/LANGPAIR",
    )
    parser.add_argument("--data_dir", default="data/", help="Data directory")
    parser.add_argument("--model", default="gemini-2.5-flash", help="Gemini name, HF model name, or local model path")
    parser.add_argument("--no-wordlist", action="store_true", help="Disable wordlist")
    parser.add_argument("--thinking", action="store_true", help="Enable chain-of-thought reasoning")
    parser.add_argument("--num_outputs", type=int, default=3, help="Number of outputs")
    parser.add_argument("--temperature", type=float, default=1.0, help="Sampling temperature")
    parser.add_argument(
        "--max_tokens",
        type=int,
        default=None,
        help="Maximum tokens to generate (default: 1028*32 for Qwen, 1028*4 for Gemini)",
    )
    parser.add_argument("--top_p", type=float, default=0.95, help="Top-p (nucleus) sampling")
    parser.add_argument("--top_k", type=int, default=20, help="Top-k sampling (local vLLM)")
    parser.add_argument("--min_p", type=float, default=0.0, help="Min-p sampling (local vLLM)")
    parser.add_argument(
        "--presence_penalty",
        type=float,
        default=1.5,
        help="Presence penalty (local vLLM)",
    )
    parser.add_argument(
        "--repetition_penalty",
        type=float,
        default=1.0,
        help="Repetition penalty (local vLLM)",
    )
    parser.add_argument("--batch_size", type=int, default=10,
                        help="Examples per batched generate call (local vLLM); "
                             "Gemini always sends one request per example")
    parser.add_argument("--timeout", type=float, default=600 * 3, help="Gemini request timeout in seconds")
    parser.add_argument("--seed", type=int, default=0, help="Seed for local vLLM sampling")
    parser.add_argument(
        "--tensor_parallel_size",
        type=int,
        default=None,
        help="Local vLLM tensor parallel size; defaults to all visible CUDA GPUs",
    )
    parser.add_argument(
        "--gpu_memory_utilization",
        type=float,
        default=0.9,
        help="Fraction of GPU memory reserved for local vLLM",
    )
    args = parser.parse_args()

    if args.batch_size < 1:
        raise SystemExit("--batch_size must be at least 1")

    is_local_vllm = not args.model.startswith("gemini-")

    if args.max_tokens is None:
        model_name = args.model.rstrip("/").split("/")[-1].lower()
        if model_name.startswith("qwen"):
            args.max_tokens = 1028 * 32
        elif args.model.startswith("gemini-"):
            args.max_tokens = 1028 * 4
        else:
            args.max_tokens = 1028 * 32

    output_dir = Path(args.output_dir) / "icl"
    data_dir = Path(args.data_dir) / args.language

    if args.resource == "grammar":
        resource = utils.format_grammar_book(data_dir / "grammar.txt")
    elif args.resource in ["examples", "parallel"]:
        examples_path = data_dir / "examples_train.jsonl"
        if args.resource == "examples":
            resource = utils.format_icl_examples(examples_path, args.language)
        else:
            resource = utils.format_icl_examples(examples_path, args.language, parallel_only=True)
    elif args.resource == "none":
        resource = ""
    else:
        raise ValueError(f"Unknown resource {args.resource}")

    resource_token_count = None
    max_preoutput_len = DEFAULT_MAX_PREOUTPUT_LEN
    if is_local_vllm:
        resource_token_count = count_resource_tokens(resource, args.model)
        required_preoutput_len = resource_token_count + PROMPT_TOKEN_HEADROOM + args.max_tokens
        # Round up to a 1024-token boundary for a small amount of extra headroom.
        required_preoutput_len = ((required_preoutput_len + 1023) // 1024) * 1024
        max_preoutput_len = max(max_preoutput_len, required_preoutput_len)
        if max_preoutput_len + 2 > DEFAULT_MAX_MODEL_LEN:
            raise SystemExit(
                f"Resource requires max_preoutput_len={max_preoutput_len:,}, leaving no "
                f"room in the {DEFAULT_MAX_MODEL_LEN:,}-token model context"
            )
        utils.cprint(
            f"Resource: {resource_token_count:,} tokens; "
            f"local max_preoutput_len={max_preoutput_len:,}; "
            f"local max_model_len={DEFAULT_MAX_MODEL_LEN:,}",
            "yellow",
        )

    test_examples = utils.load_jsonl(data_dir / "examples_test.jsonl")

    # The client is initialized lazily, but at most once across language pairs.
    client = None

    for langpair in utils.get_langpairs(args.language):
        prepared_test_examples = utils.prepare_examples_for_translation(test_examples, langpair)
        wordlist = None if args.no_wordlist else utils.format_wordlist(data_dir / "wordlist.json", langpair)

        output_path = build_output_path(output_dir, args.language, langpair, args.model, args.resource, args.thinking)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        src_lang, tgt_lang = utils.get_langs_from_langpair(langpair)

        utils.cprint("=== Translation Settings ===", "bold")
        utils.cprint(f"  Language Pair:    {src_lang} -> {tgt_lang}", "blue")
        utils.cprint(f"  Output:            {output_path}", "blue")
        utils.cprint(f"  Model:             {args.model}", "blue")
        utils.cprint(f"  Language Resource: {args.resource}", "blue")
        utils.cprint(
            f"  Wordlist:          {'off' if args.no_wordlist else 'on'}", "red" if args.no_wordlist else "green"
        )
        utils.cprint(f"  Thinking:          {'on' if args.thinking else 'off'}", "green" if args.thinking else "orange")
        utils.cprint(f"  Batch size:        {args.batch_size}", "blue")
        utils.cprint("=== Sampling ===", "bold")
        utils.cprint(f"  temperature={args.temperature}", "yellow")
        utils.cprint(f"  top_p={args.top_p}", "yellow")
        utils.cprint(f"  top_k={args.top_k}", "yellow")
        utils.cprint(f"  min_p={args.min_p}", "yellow")
        utils.cprint(f"  presence_penalty={args.presence_penalty}", "yellow")
        utils.cprint(f"  repetition_penalty={args.repetition_penalty}", "yellow")
        utils.cprint(f"  max_tokens={args.max_tokens}", "yellow")

        completed_ids = set()
        timing_enabled = not output_path.exists() or output_path.stat().st_size == 0
        if output_path.exists():
            completed_ids = {ex["id"] for ex in utils.load_jsonl(output_path)}

        # Build prompts for all pending examples up front so they can be
        # submitted to the backend in batches instead of one at a time.
        pending_examples = [ex for ex in prepared_test_examples if ex["id"] not in completed_ids]
        pending_prompts = [
            build_prompt(src_lang, tgt_lang, ex["src"], resource, wordlist)
            for ex in pending_examples
        ]

        timing_label = (
            f"{args.language}/{langpair} resource={args.resource} model={args.model} "
            f"thinking={'on' if args.thinking else 'off'}"
        )
        timing_start = None
        timed_examples_completed = 0

        for chunk_start in tqdm(
            range(0, len(pending_examples), args.batch_size),
            desc=langpair,
            total=(len(pending_examples) + args.batch_size - 1) // args.batch_size,
        ):
            chunk_examples = pending_examples[chunk_start : chunk_start + args.batch_size]
            chunk_prompts = pending_prompts[chunk_start : chunk_start + args.batch_size]

            if client is None:
                client_kwargs = {
                    "num_samples": args.num_outputs,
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
                    client_kwargs["max_model_len"] = DEFAULT_MAX_MODEL_LEN
                client = create_client(args.model, **client_kwargs)

            if timing_enabled and timing_start is None:
                timing_start = time.perf_counter()

            results = client.generate(chunk_prompts)
            rows = [
                {
                    "id": example["id"],
                    "src": example["src"],
                    "translations": translations,
                    "reasonings": reasonings,
                    "errors": errors,
                }
                for example, (translations, reasonings, errors) in zip(chunk_examples, results, strict=True)
            ]
            utils.output_jsonl(output_path, rows, append=True)

            if timing_enabled:
                timed_examples_completed += len(rows)
                maybe_log_timing(timing_label, timed_examples_completed, timing_start)


if __name__ == "__main__":
    main()