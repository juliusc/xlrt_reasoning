"""Evaluate fine-tuned translation outputs across dataset configurations.

Run from the repository root with comma-separated training configuration values:

    pixi run -e inference python scripts/evaluate_finetuned.py \
        kalamang,moloko --translation_resource grammar,examples \
        --translation_reasoning yes --generation_mode greedy

Every combination of the supplied values is evaluated. Boolean options accept
comma-separated true/false values; for example, ``--add_dict false,true``
evaluates runs both without and with the dictionary task.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
###### BEGIN TEMPORARY
import tempfile
###### END TEMPORARY
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Any, Callable, Iterable, TypeVar

import pandas as pd

from evaluate_icl import evaluate_file
from lib import utils
from lib.data import (
    MORPH_RESOURCE_OPTIONS,
    MORPH_TASK_OPTIONS,
    DatasetConfig,
)
from translate_finetuned import (
    MODEL_NAME,
    VALID_REASONING_SETTINGS,
    discover_checkpoints,
)

T = TypeVar("T")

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
DISPLAY_COLUMNS = [
    "Split",
    "Selection",
    "Model",
    "Prompt",
    "UseDict",
    "Thinking",
    "Sampling",
    "N",
    "Runs",
    "chrF++",
    "Std",
]
RUN_SETTING_DISPLAY_COLUMNS = (
    ("translation_resource", "Prompt"),
    ("translation_reasoning", "TranslationReasoning"),
    ("morphology_task", "MorphologyTask"),
    ("morphology_resource", "MorphologyResource"),
    ("morphology_reasoning", "MorphologyReasoning"),
    ("add_dict", "UseDict"),
    ("num_translation_rationales", "NumRationales"),
    ("num_train_epochs", "NumTrainEpochs"),
    ("seed", "Seed"),
    ("rationale_model", "RationaleModel"),
    ("debug", "Debug"),
)
SUMMARY_DISPLAY_COLUMNS = ["N", "Runs", "chrF++", "Std"]


def get_display_columns(args: argparse.Namespace) -> list[str]:
    """Include run-setting columns when their CLI arguments contain multiple values."""
    columns = [
        column for column in DISPLAY_COLUMNS if column not in SUMMARY_DISPLAY_COLUMNS
    ]
    for argument, column in RUN_SETTING_DISPLAY_COLUMNS:
        values = getattr(args, argument, [])
        if len(values) > 1 and column not in columns:
            columns.append(column)
    return [*columns, *SUMMARY_DISPLAY_COLUMNS]


SORT_COLUMNS = [
    "Language",
    "Dir",
    "Split",
    "Selection",
    "Model",
    "Prompt",
    "UseDict",
    "Thinking",
    "Sampling",
]


@dataclass(frozen=True)
class RunSpec:
    config: DatasetConfig
    num_train_epochs: int
    debug: bool


def csv_values(
    *,
    choices: Iterable[str] | None = None,
    cast: Callable[[str], T] = str,
) -> Callable[[str], list[T]]:
    """Return an argparse converter for deduplicated comma-separated values."""
    valid_choices = tuple(choices) if choices is not None else None

    def parse(value: str) -> list[T]:
        raw_values = [part.strip() for part in value.split(",") if part.strip()]
        if not raw_values:
            raise argparse.ArgumentTypeError("expected at least one comma-separated value")
        if valid_choices is not None:
            invalid = [item for item in raw_values if item not in valid_choices]
            if invalid:
                raise argparse.ArgumentTypeError(
                    f"invalid value(s) {', '.join(invalid)}; "
                    f"choose from {', '.join(valid_choices)}"
                )

        values: list[T] = []
        for item in raw_values:
            try:
                converted = cast(item)
            except ValueError as error:
                raise argparse.ArgumentTypeError(str(error)) from error
            if converted not in values:
                values.append(converted)
        return values

    return parse


def csv_booleans(value: str) -> list[bool]:
    """Parse deduplicated comma-separated true/false values."""
    values: list[bool] = []
    raw_values = [part.strip().lower() for part in value.split(",") if part.strip()]
    if not raw_values:
        raise argparse.ArgumentTypeError("expected comma-separated true/false values")

    for item in raw_values:
        if item == "true":
            converted = True
        elif item == "false":
            converted = False
        else:
            raise argparse.ArgumentTypeError(
                f"invalid Boolean value {item!r}; expected true or false"
            )
        if converted not in values:
            values.append(converted)
    return values


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate fine-tuned outputs for every supplied configuration combination"
    )

    # Run-identity arguments: keep these in sync with scripts/train.py.
    parser.add_argument("language", type=csv_values(), help="Comma-separated languages")
    parser.add_argument(
        "--translation_resource",
        "--translation-resource",
        default=["none"],
        type=csv_values(choices=["none", "grammar", "examples", "parallel"]),
        help="Comma-separated translation resources used for training",
    )
    parser.add_argument(
        "--translation_reasoning",
        "--translation-reasoning",
        required=True,
        type=csv_values(choices=["yes", "no", "both"]),
        help="Comma-separated reasoning settings used for translation rows",
    )
    parser.add_argument(
        "--morphology_task",
        "--morphology-task",
        default=["none"],
        type=csv_values(choices=MORPH_TASK_OPTIONS),
    )
    parser.add_argument(
        "--morphology_resource",
        "--morphology-resource",
        default=["none"],
        type=csv_values(choices=MORPH_RESOURCE_OPTIONS),
    )
    parser.add_argument(
        "--morphology_reasoning",
        "--morphology-reasoning",
        default=["none"],
        type=csv_values(choices=["yes", "no", "both", "none"]),
    )
    parser.add_argument(
        "--add_dict",
        "--add-dict",
        default=[False],
        type=csv_booleans,
        metavar="{true,false}[,{true,false}...]",
        help="Comma-separated true/false values (default: false)",
    )
    parser.add_argument(
        "--num_translation_rationales",
        "--num-translation-rationales",
        default=[4],
        type=csv_values(cast=int),
    )
    parser.add_argument(
        "--num_train_epochs",
        "--num-train-epochs",
        default=[8],
        type=csv_values(cast=int),
        help="Comma-separated epoch counts used to resolve training runs",
    )
    parser.add_argument("--work_dir", "--work-dir", default="output")
    parser.add_argument("--seed", default=[0], type=csv_values(cast=int))
    parser.add_argument("--rationale_model", "--rationale-model", default=["Qwen3.5-9B"], type=csv_values())
    parser.add_argument("--data_dir", "--data-dir", default="data")
    parser.add_argument(
        "--debug",
        default=[False],
        type=csv_booleans,
        metavar="{true,false}[,{true,false}...]",
        help="Comma-separated true/false values (default: false)",
    )

    # Output-selection arguments are not part of the training-run hash.
    parser.add_argument(
        "--generation_mode",
        "--generation-mode",
        default=["greedy"],
        type=csv_values(choices=["greedy"]),
        help="Comma-separated generation modes to evaluate (default: greedy)",
    )
    parser.add_argument(
        "--checkpoint_selection",
        "--checkpoint-selection",
        default=["loss"],
        type=csv_values(choices=["loss", "chrF++", "final"]),
        help=(
            "Comma-separated checkpoint selection methods. loss minimizes eval_loss; "
            "chrF++ maximizes heldout chrF++ separately for each direction; "
            "final uses the latest checkpoint (default: loss)"
        ),
    )
    parser.add_argument(
        "--splits",
        default=["heldout", "test"],
        type=csv_values(choices=["heldout", "test"]),
    )
    parser.add_argument(
        "--output_dir",
        "--output-dir",
        type=Path,
        default=None,
        help=(
            "Translation output base used by translate_finetuned.py. "
            "Defaults to --work-dir."
        ),
    )
    parser.add_argument(
        "--results_csv",
        "--results-csv",
        type=Path,
        default=None,
        help="Optional path for full machine-readable per-output results",
    )
    return parser.parse_args()


def build_run_specs(args: argparse.Namespace) -> list[RunSpec]:
    """Build the Cartesian product of all training-run identity arguments."""
    combinations = itertools.product(
        args.language,
        args.translation_resource,
        args.translation_reasoning,
        args.morphology_task,
        args.morphology_resource,
        args.morphology_reasoning,
        args.add_dict,
        args.num_translation_rationales,
        args.num_train_epochs,
        args.seed,
        args.rationale_model,
        args.debug,
    )
    specs = []
    for (
        language,
        translation_resource,
        translation_reasoning,
        morphology_task,
        morphology_resource,
        morphology_reasoning,
        add_dict,
        num_rationales,
        num_train_epochs,
        seed,
        rationale_model,
        debug,
    ) in combinations:
        if num_rationales < 1:
            raise ValueError("--num_translation_rationales values must be at least 1")
        if num_train_epochs < 1:
            raise ValueError("--num_train_epochs values must be at least 1")
        config = DatasetConfig(
            language=language,
            data_dir=args.data_dir,
            rationale_dir=str(Path(args.work_dir) / "rationale"),
            rationale_model=rationale_model,
            use_translation=translation_resource,
            translation_reasoning=translation_reasoning,
            use_morph=morphology_task,
            morph_resource=morphology_resource,
            morph_reasoning=morphology_reasoning,
            use_dict=add_dict,
            num_rationales=num_rationales,
            seed=seed,
        )
        config.validate()
        specs.append(RunSpec(config, num_train_epochs, debug))
    return specs


def checkpoint_step(checkpoint: Path) -> int:
    return int(checkpoint.name.removeprefix("checkpoint-"))


def latest_eval_loss(checkpoint: Path) -> float:
    """Return the most recent eval_loss recorded at this checkpoint."""
    state_path = checkpoint / "trainer_state.json"
    state = json.loads(state_path.read_text(encoding="utf-8"))
    for entry in reversed(state.get("log_history", [])):
        if "eval_loss" in entry:
            loss = float(entry["eval_loss"])
            if not math.isfinite(loss):
                raise ValueError(f"Non-finite eval_loss in {state_path}")
            return loss
    raise ValueError(f"No eval_loss found in {state_path}")


def prediction_path(
    output_root: Path,
    config: DatasetConfig,
    model_dir: Path,
    checkpoint: Path,
    split: str,
    langpair: str,
    thinking: bool,
    generation_mode: str,
) -> Path:
    return utils.get_finetuned_output_path(
        output_root,
        split,
        config.language,
        langpair,
        model_dir,
        checkpoint,
        config.use_translation,
        thinking,
        generation_mode,
    )


def evaluate_cached(
    predictions_path: Path,
    gold_path: Path,
    langpair: str,
    cache: dict[Path, dict[str, Any]],
) -> dict[str, Any]:
    if predictions_path not in cache:
        ###### BEGIN TEMPORARY
        split = gold_path.stem.removeprefix("examples_")
        excluded_ids = (
            GYELI_LEAKED_IDS.get(split, set())
            if gold_path.parent.name == "gyeli"
            else set()
        )
        if excluded_ids:
            with tempfile.TemporaryDirectory() as temporary_directory:
                filtered_paths = {}
                for kind, source_path in (
                    ("predictions", predictions_path),
                    ("gold", gold_path),
                ):
                    destination_path = Path(temporary_directory) / f"{kind}.jsonl"
                    with source_path.open(encoding="utf-8") as source, destination_path.open(
                        "w", encoding="utf-8"
                    ) as destination:
                        for line in source:
                            if line.strip() and json.loads(line)["id"] not in excluded_ids:
                                destination.write(line)
                    filtered_paths[kind] = destination_path
                cache[predictions_path] = evaluate_file(
                    filtered_paths["predictions"], filtered_paths["gold"], langpair
                )
            return cache[predictions_path]
        ###### END TEMPORARY
        cache[predictions_path] = evaluate_file(predictions_path, gold_path, langpair)
    return cache[predictions_path]


def heldout_chrf_score(
    args: argparse.Namespace,
    output_root: Path,
    config: DatasetConfig,
    model_dir: Path,
    checkpoint: Path,
    langpair: str,
    cache: dict[Path, dict[str, Any]],
) -> float:
    """Average heldout chrF++ for one direction across generation settings."""
    gold_path = Path(args.data_dir) / config.language / "examples_heldout.jsonl"
    scores = []
    for thinking, generation_mode in itertools.product(
        VALID_REASONING_SETTINGS[config.translation_reasoning],
        args.generation_mode,
    ):
        path = prediction_path(
            output_root,
            config,
            model_dir,
            checkpoint,
            "heldout",
            langpair,
            thinking,
            generation_mode,
        )
        if not path.is_file():
            raise FileNotFoundError(f"Required heldout output is missing: {path}")
        result = evaluate_cached(path, gold_path, langpair, cache)
        scores.append(result["chrF++"])
    return mean(scores)


def select_checkpoint(
    selection_mode: str,
    args: argparse.Namespace,
    output_root: Path,
    config: DatasetConfig,
    model_dir: Path,
    checkpoints: list[Path],
    langpair: str,
    cache: dict[Path, dict[str, Any]],
) -> tuple[Path, float | None]:
    """Select one checkpoint for a direction, preferring the earliest step on ties."""
    if selection_mode == "final":
        return max(checkpoints, key=checkpoint_step), None

    scored: list[tuple[Path, float]] = []
    for checkpoint in checkpoints:
        try:
            if selection_mode == "loss":
                score = latest_eval_loss(checkpoint)
            else:
                score = heldout_chrf_score(
                    args, output_root, config, model_dir, checkpoint, langpair, cache
                )
        except Exception as error:
            print(f"SKIPPING CHECKPOINT: {checkpoint}: {error}", file=sys.stderr)
            continue
        scored.append((checkpoint, score))

    if not scored:
        raise ValueError(f"No usable checkpoints for {selection_mode} selection in {model_dir}")
    if selection_mode == "loss":
        return min(scored, key=lambda item: (item[1], checkpoint_step(item[0])))
    return min(scored, key=lambda item: (-item[1], checkpoint_step(item[0])))


def evaluate_runs(args: argparse.Namespace, specs: list[RunSpec]) -> tuple[list[dict[str, Any]], dict[str, int]]:
    output_base = (
        args.output_dir.expanduser().resolve()
        if args.output_dir is not None
        else Path(args.work_dir).expanduser().resolve()
    )
    output_root = output_base / "translation_finetuned"
    rows: list[dict[str, Any]] = []
    counts = {"matched_runs": 0, "missing_runs": 0, "missing_outputs": 0, "failed": 0}
    cache: dict[Path, dict[str, Any]] = {}

    for spec in specs:
        config = spec.config
        model_dir, _, _ = utils.resolve_training_run_directory(
            config,
            args.work_dir,
            MODEL_NAME,
            spec.num_train_epochs,
            spec.debug,
            create=False,
        )
        model_dir = model_dir.resolve()
        if not model_dir.is_dir():
            print(f"MISSING RUN: {model_dir}", file=sys.stderr)
            counts["missing_runs"] += 1
            continue

        try:
            checkpoints = discover_checkpoints(model_dir)
        except (OSError, ValueError) as error:
            print(f"SKIPPING RUN: {error}", file=sys.stderr)
            counts["missing_runs"] += 1
            continue
        counts["matched_runs"] += 1

        for selection_mode, langpair in itertools.product(
            args.checkpoint_selection,
            utils.get_langpairs(config.language),
        ):
            try:
                checkpoint, selection_score = select_checkpoint(
                    selection_mode,
                    args,
                    output_root,
                    config,
                    model_dir,
                    checkpoints,
                    langpair,
                    cache,
                )
            except Exception as error:
                print(f"CHECKPOINT SELECTION FAILED: {error}", file=sys.stderr)
                counts["failed"] += 1
                continue
            score_text = (
                f" score={selection_score:.6f}" if selection_score is not None else ""
            )
            print(
                f"SELECTED {selection_mode} {langpair}: {checkpoint}{score_text}",
                file=sys.stderr,
            )

            for split, thinking, generation_mode in itertools.product(
                args.splits,
                VALID_REASONING_SETTINGS[config.translation_reasoning],
                args.generation_mode,
            ):
                predictions_path = prediction_path(
                    output_root,
                    config,
                    model_dir,
                    checkpoint,
                    split,
                    langpair,
                    thinking,
                    generation_mode,
                )
                if not predictions_path.is_file():
                    print(f"MISSING OUTPUT: {predictions_path}", file=sys.stderr)
                    counts["missing_outputs"] += 1
                    continue

                gold_path = Path(args.data_dir) / config.language / f"examples_{split}.jsonl"
                try:
                    result = evaluate_cached(predictions_path, gold_path, langpair, cache)
                except Exception as error:
                    print(f"EVALUATION FAILED: {predictions_path}: {error}", file=sys.stderr)
                    counts["failed"] += 1
                    continue

                rows.append(
                    {
                        "Language": config.language,
                        "Dir": langpair,
                        "Split": split,
                        "Selection": selection_mode,
                        "SelectionScore": selection_score,
                        "Run": model_dir.name,
                        "Checkpoint": checkpoint.name,
                        "Model": f"{model_dir.name}_{checkpoint.name}",
                        "Prompt": config.use_translation,
                        "Thinking": "thinking" if thinking else "nothinking",
                        "Sampling": generation_mode,
                        "TranslationReasoning": config.translation_reasoning,
                        "MorphologyTask": config.use_morph,
                        "MorphologyResource": config.morph_resource,
                        "MorphologyReasoning": config.morph_reasoning,
                        "UseDict": config.use_dict,
                        "NumRationales": config.num_rationales,
                        "RationaleModel": config.rationale_model,
                        "Seed": config.seed,
                        "NumTrainEpochs": spec.num_train_epochs,
                        "Debug": spec.debug,
                        "Predictions": str(predictions_path),
                        **result,
                    }
                )

    return rows, counts


def print_results(
    rows: list[dict[str, Any]], display_columns: list[str]
) -> pd.DataFrame:
    """Print one table per language direction and return the full result table."""
    table = pd.DataFrame(rows).sort_values(SORT_COLUMNS).reset_index(drop=True)
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(row["Language"], row["Dir"])].append(row)

    with pd.option_context(
        "display.max_rows",
        None,
        "display.max_columns",
        None,
        "display.width",
        180,
    ):
        for language, direction in sorted(grouped):
            direction_table = pd.DataFrame(grouped[(language, direction)]).sort_values(
                [column for column in SORT_COLUMNS if column not in {"Language", "Dir"}]
            )
            print(f"\n{language} / {direction}")
            print(
                direction_table.to_string(
                    index=False,
                    columns=display_columns,
                    formatters={"chrF++": "{:.2f}".format, "Std": "{:.2f}".format},
                )
            )
    return table


def main() -> int:
    args = parse_args()
    try:
        specs = build_run_specs(args)
    except ValueError as error:
        print(f"CONFIGURATION ERROR: {error}", file=sys.stderr)
        return 2

    rows, counts = evaluate_runs(args, specs)
    if rows:
        table = print_results(rows, get_display_columns(args))
        if args.results_csv is not None:
            results_path = args.results_csv.expanduser()
            results_path.parent.mkdir(parents=True, exist_ok=True)
            table.to_csv(results_path, index=False)
            print(f"Wrote {len(table)} results to {results_path}", file=sys.stderr)

    print(
        "EVALUATION SUMMARY: "
        f"matched_runs={counts['matched_runs']} evaluated={len(rows)} "
        f"missing_runs={counts['missing_runs']} "
        f"missing_outputs={counts['missing_outputs']} failed={counts['failed']}",
        file=sys.stderr,
    )
    return 0 if rows and not counts["failed"] else 1


if __name__ == "__main__":
    sys.exit(main())
