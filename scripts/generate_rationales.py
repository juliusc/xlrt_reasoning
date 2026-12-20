"""Generate reasoning traces for bidirectional translation tasks."""

import argparse
from collections import Counter
from pathlib import Path

from tqdm import tqdm

from lib import gemini, utils


DIRECTIONS = ("to_eng", "from_eng")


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


def format_parallel_examples(examples, language, include_gloss=False):
    """Format parallel examples for inclusion in a prompt."""
    language = language.capitalize()
    formatted = []

    for example in examples:
        lines = [f"{language}: {example['src']}"]

        if include_gloss:
            if "segmentation" in example:
                lines.append(f"Segmentation: {example['segmentation']}")
            if "gloss" in example:
                lines.append(f"Gloss: {example['gloss']}")

        lines.append(f"English: {example['eng']}")
        formatted.append("\n".join(lines))

    return "\n\n".join(formatted)


def build_output_path(output_dir, mode, model, thinking):
    model_slug = model.split("/")[-1].lower().replace(".", "_").replace("-", "_")
    thinking_slug = "thinking" if thinking else "nothinking"
    filename = f"{mode}__{model_slug}__{thinking_slug}.jsonl"
    return Path(output_dir) / filename


def parse_args():
    parser = argparse.ArgumentParser(description="Generate translation rationales using Gemini.")
    parser.add_argument(
        "language",
        help="Language directory name",
    )
    parser.add_argument(
        "mode",
        choices=[
            "translation_grammar",
            "translation_parallelnogloss",
            "translation_parallelgloss",
            "translationnogloss",
        ],
        help="Resource used to generate translation rationales",
    )
    parser.add_argument(
        "split",
        choices=["train", "validation"],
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
        help="Directory for generated JSONL output",
    )
    parser.add_argument(
        "--model",
        default="gemini-2.5-flash",
        help="Gemini model name",
    )
    parser.add_argument(
        "--num-outputs",
        type=int,
        default=8,
        help="Required number of successful outputs per example and direction",
    )
    parser.add_argument(
        "--thinking",
        action="store_true",
        help="Enable chain-of-thought reasoning",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=1.0,
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=1024 * 32,
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=0.95,
    )
    return parser.parse_args()


def main():
    args = parse_args()

    language = args.language
    language_code = args.language_code or language[0]
    language_data_dir = Path(args.data_dir) / language

    examples_path = (
        Path(args.examples_path) if args.examples_path else language_data_dir / f"examples_{args.split}.jsonl"
    )

    # Some source files contain examples without a source sentence.
    examples = [example for example in utils.load_jsonl(str(examples_path)) if "src" in example]

    wordlist_path = language_data_dir / "wordlist.json"
    to_eng_wordlist = utils.format_wordlist(
        wordlist_path,
        f"{language_code}e",
    )
    from_eng_wordlist = utils.format_wordlist(
        wordlist_path,
        f"e{language_code}",
    )

    if args.mode == "translation_grammar":
        resource_heading = "Grammar"
        resource = (language_data_dir / "grammar.txt").read_text(encoding="utf-8")
    else:
        resource_heading = "Parallel examples"
        resource = format_parallel_examples(
            examples,
            language,
            include_gloss=args.mode == "translation_parallelgloss",
        )

    output_dir = Path(args.output_dir) if args.output_dir else Path("results") / "rationale" / language
    output_path = build_output_path(
        output_dir,
        args.mode,
        args.model,
        args.thinking,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Count successful completions separately for each example and direction.
    # Error rows are retained in the output but retried on subsequent runs.
    completed_counts = Counter()
    if output_path.exists():
        completed_counts = Counter(
            (row["id"], row["direction"])
            for row in utils.load_jsonl(str(output_path))
            if ("id" in row and row.get("direction") in DIRECTIONS and row.get("error") is None)
        )

    model = gemini.Gemini(
        api_key=utils.load_api_key("google"),
        num_samples=args.num_outputs,
        model_name=args.model,
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
        thinking_budget=-1 if args.thinking else 0,
    )

    for example in tqdm(
        examples,
        desc=f"{language}/{args.mode}",
    ):
        example_id = example["id"]

        # Skip the example only when both directions are complete.
        if all(completed_counts[(example_id, direction)] >= args.num_outputs for direction in DIRECTIONS):
            continue

        prompts = build_translation_prompts(
            resource_heading,
            resource,
            to_eng_wordlist,
            from_eng_wordlist,
            example,
            language,
        )
        example_outputs = []

        for prompt, data_row in prompts:
            direction = data_row["direction"]
            count_key = (example_id, direction)
            num_missing = args.num_outputs - completed_counts[count_key]

            # This direction already has enough successful completions.
            if num_missing <= 0:
                continue

            # Reuse the client, but request only the missing completions.
            model.num_samples = num_missing
            llm_outputs, llm_reasonings, llm_errors = model.query(prompt)

            num_generated = 0
            for text, hidden_reasoning, error in zip(
                llm_outputs,
                llm_reasonings,
                llm_errors,
            ):
                example_outputs.append(
                    {
                        "id": example_id,
                        **data_row,
                        "reasoning": text,
                        "hidden_reasoning": hidden_reasoning,
                        "error": error,
                    }
                )

                # Failed generations do not count as completed.
                if error is None:
                    num_generated += 1

            completed_counts[count_key] += num_generated

        # Write only after all required work for this example has completed.
        utils.output_jsonl(
            str(output_path),
            example_outputs,
            append=True,
        )


if __name__ == "__main__":
    main()
