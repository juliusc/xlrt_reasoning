import argparse
import json
import re
import unicodedata
from pathlib import Path
from statistics import mean, pstdev

import pandas as pd
import sacrebleu

from lib import utils

###### BEGIN TEMPORARY
GYELI_LEAKED_IDS = {
    "heldout": {
        6, 24, 27, 40, 56, 61, 62, 68, 72, 78, 89, 92, 116, 124, 131, 156,
        157, 162, 166, 170, 181, 199, 212, 218, 230, 232, 233, 237, 239, 247,
        252, 253,
    },
    "test": {
        1, 15, 16, 17, 19, 20, 22, 24, 25, 30, 32, 33, 40, 43, 47, 48, 50,
        52, 53, 62, 63, 71, 72, 73, 82, 86, 93, 96, 102, 110, 122, 123, 125,
        126, 134, 149, 153, 157, 161, 164, 166, 168, 171, 174, 177, 187, 191,
        193, 194, 195, 197, 198, 199, 202, 205, 206, 207, 211, 229, 230, 231,
        233, 235, 244, 251, 261, 267, 268, 275, 282,
    },
}
###### END TEMPORARY

def normalize_unicode(s):
    # Gemini sometimes returns literal "\uXXXX" sequences as text.
    # Decode only those sequences without altering existing Unicode text.
    s = re.sub(
        r"(?:\\u[0-9a-fA-F]{4})+",
        lambda match: json.loads(f'"{match.group()}"'),
        s,
    )

    # Make precomposed and decomposed representations comparable.
    return unicodedata.normalize("NFC", s)


def clean(s):
    s = normalize_unicode(s)

    # Models tend to output clitic markers "=" when translating English -> Kalamang.
    s = re.sub(r"[=-]", "", s)
    s = s.lower()

    # Qwen often appends thinking or an explanation after the translation;
    # keep only the first line.
    return s.split("\n")[0]


def evaluate_file(predictions_path, gold_path, direction):
    preds = utils.load_jsonl(predictions_path)
    gold = utils.load_jsonl(gold_path)
    ###### BEGIN TEMPORARY
    gold_path = Path(gold_path)
    split = gold_path.stem.removeprefix("examples_")
    excluded_ids = (
        GYELI_LEAKED_IDS.get(split, set())
        if gold_path.parent.name == "gyeli"
        else set()
    )
    if excluded_ids:
        preds = [example for example in preds if example["id"] not in excluded_ids]
        gold = [example for example in gold if example["id"] not in excluded_ids]
    ###### END TEMPORARY

    pred_lookup = {p["id"]: p for p in preds}

    # ek/em: English -> target language, so the reference is in "src".
    # ke/me: target language -> English, so the reference is in "eng".
    target_field = "eng" if direction.endswith("e") else "src"

    num_runs = max(
        (len(p.get("translations", [])) for p in preds),
        default=0,
    )
    if num_runs == 0:
        raise ValueError(f"No translations found in {predictions_path}")

    scores = []
    evaluated_counts = []

    for run_index in range(num_runs):
        hyps, refs = [], []

        for example in gold:
            pred = pred_lookup.get(example["id"])
            if pred is None:
                continue

            translations = pred["translations"]
            if run_index >= len(translations):
                continue

            translation = translations[run_index]
            if translation is None:
                errors = pred.get("errors") or []
                error = errors[run_index] if run_index < len(errors) else "UNKNOWN_ERROR"
                print(f"Skipping prediction in {predictions_path}, id={example['id']}, run={run_index + 1}: {error}")
                continue
            if not translation:
                print(f"Empty prediction in {predictions_path}, id={example['id']}, run={run_index + 1}")
                # raise ValueError(
                #     f"Empty prediction in {predictions_path}, "
                #     f"id={example['id']}, run={run_index + 1}"
                # )

            hyps.append(clean(translation))
            refs.append(clean(example[target_field]))

        if not hyps:
            raise ValueError(f"No predictions matched {gold_path} for run {run_index + 1}")

        # word_order=2 enables word n-grams, i.e. chrF++.
        chrf = sacrebleu.corpus_chrf(
            hyps,
            [refs],
            word_order=2,
        )
        scores.append(chrf.score)
        evaluated_counts.append(len(hyps))

    return {
        "N": max(evaluated_counts),
        "Runs": len(scores),
        "chrF++": mean(scores),
        "Std": pstdev(scores) if len(scores) > 1 else 0.0,
    }


def evaluate_directory(input_dir, data_dir):
    input_dir = Path(input_dir)
    data_dir = Path(data_dir)
    rows = []

    prediction_files = sorted(input_dir.rglob("*_random.jsonl"))
    if not prediction_files:
        raise FileNotFoundError(f"No random .jsonl files found under {input_dir}")

    for predictions_path in prediction_files:
        direction = predictions_path.parts[-2]
        language = predictions_path.parts[-3]

        gold_path = data_dir / language / "examples_test.jsonl"

        if not gold_path.exists():
            raise FileNotFoundError(f"Gold file not found: {gold_path}")

        result = evaluate_file(
            predictions_path,
            gold_path,
            direction,
        )

        # Example: gemini_parallel_nothinking_random.jsonl
        match = re.match(
            r"(?P<model>.+)_(?P<prompt>none|examples|grammar|parallel)_"
            r"(?P<thinking>thinking|nothinking)_(?P<sampling>random)$",
            predictions_path.stem,
        )
        if match is None:
            raise ValueError(
                f"Prediction filename does not follow MODEL_RESOURCE_THINKING_SAMPLING.jsonl: "
                f"{predictions_path}. Migrate existing sampling outputs with "
                "scripts/migrate_sampling_filenames.py."
            )
        metadata = match.groupdict()

        rows.append(
            {
                "Language": language,
                "Dir": direction,
                "Model": metadata["model"],
                "Prompt": metadata["prompt"],
                "Thinking": metadata["thinking"],
                "Sampling": metadata["sampling"],
                **result,
            }
        )

    table = pd.DataFrame(rows).sort_values(
        [
            "Language",
            "Dir",
            "Model",
            "Prompt",
            "Thinking",
            "Sampling",
        ]
    )

    with pd.option_context(
        "display.max_rows",
        None,
        "display.max_columns",
        None,
        "display.width",
        160,
    ):
        print(
            table.to_string(
                index=False,
                formatters={
                    "chrF++": "{:.2f}".format,
                    "Std": "{:.2f}".format,
                },
            )
        )

    return table


def main():
    parser = argparse.ArgumentParser(description="Evaluate all translation outputs with chrF++")
    parser.add_argument(
        "input_dir",
        help="Root directory containing prediction files, e.g. output/icl",
    )
    parser.add_argument(
        "--data-dir",
        default="data",
        help=("Directory containing language gold-data folders (default: data)"),
    )
    args = parser.parse_args()

    evaluate_directory(args.input_dir, args.data_dir)


if __name__ == "__main__":
    main()
