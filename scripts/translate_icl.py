import argparse
from pathlib import Path

from lib import gemini, utils
from openai import OpenAI
from tqdm import tqdm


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
    output_dir: str, language: str, language_pair: str, model: str, resource: str, thinking: bool
) -> Path:
    if model.startswith("Qwen"):
        model_str = "qwen"
    elif model.startswith("gemini"):
        model_str = "gemini"

    output_subdir = output_dir / language / language_pair
    thinking_str = "thinking" if thinking else "nothinking"
    filename = f"{model_str}_{resource}_{thinking_str}.jsonl"
    return output_subdir / filename


def main():
    parser = argparse.ArgumentParser(description="Translate sentences using vLLM or Gemini")
    parser.add_argument("language", help="kalamang, fwe, or moloko")
    parser.add_argument("resource", help="'grammar', 'examples', 'parallel', or 'none'")
    parser.add_argument("--output_dir", type=str, default="output", help="Output directory")
    parser.add_argument("--data_dir", default="data/", help="Data directory")
    parser.add_argument("--model", default="gemini-2.5-flash", help="Model name")
    parser.add_argument("--no-wordlist", action="store_true", help="Disable wordlist")
    parser.add_argument("--thinking", action="store_true", help="Enable chain-of-thought reasoning")
    parser.add_argument("--num_outputs", type=int, default=3, help="Number of outputs")
    parser.add_argument("--temperature", type=float, default=1.0, help="Sampling temperature")
    parser.add_argument("--max_tokens", type=int, default=2048, help="Maximum tokens to generate")
    parser.add_argument("--top_p", type=float, default=0.95, help="Top-p (nucleus) sampling")
    parser.add_argument("--timeout", type=float, default=600 * 3, help="Request timeout in seconds")
    args = parser.parse_args()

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

    test_examples = utils.load_jsonl(f"data/{args.language}/examples_test.jsonl")

    for langpair in utils.get_langpairs(args.language):
        prepared_test_examples = utils.prepare_examples_for_translation(test_examples, langpair)
        wordlist = utils.format_wordlist(data_dir / "wordlist.json", langpair)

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
        utils.cprint("=== Sampling ===", "bold")
        utils.cprint(f"  temperature={args.temperature}", "yellow")
        utils.cprint(f"  max_tokens={args.max_tokens}", "yellow")

        completed_ids = set()
        if output_path.exists():
            completed_ids = {ex["id"] for ex in utils.load_jsonl(output_path)}

        if args.model.startswith("gemini-"):
            g = gemini.Gemini(
                api_key=utils.load_api_key("google"),
                model_name=args.model,
                num_samples=args.num_outputs,
                temperature=args.temperature,
                top_p=args.top_p,
                max_tokens=args.max_tokens,
                thinking_budget=-1 if args.thinking else 0,
            )

            for example in tqdm(prepared_test_examples):
                if example["id"] in completed_ids:
                    continue
                prompt = build_prompt(src_lang, tgt_lang, example["src"], resource, wordlist)
                translations, reasonings, errors = g.query(prompt)

                row = {
                    "id": example["id"],
                    "src": example["src"],
                    "translations": translations,
                    "reasonings": reasonings,
                    "errors": errors,
                }

                utils.output_jsonl(output_path, [row], append=True)


if __name__ == "__main__":
    main()
