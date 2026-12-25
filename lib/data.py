"""Dataset construction for fine-tuning.

This module is intentionally free of any unsloth import so that dataset
construction can be tested with a plain transformers tokenizer. The only
requirement on `tokenizer` is that it supports `apply_chat_template`.
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Set, Tuple

from lib.utils import load_json, load_jsonl

TRANSLATION_RESOURCES = ("grammar", "examples", "parallel")
TRANSLATION_REASONING_OPTIONS = ("yes", "no", "both", "none")
MORPH_TASK_OPTIONS = ("sur_seg", "all", "none")
MORPH_RESOURCE_OPTIONS = ("none", "grammar", "examples", "parallel")
MORPH_TASKS = {"sur_seg": ("sur_seg",), "all": ("sur_seg", "seg_gloss")}


@dataclass
class DatasetConfig:
    language: str
    data_dir: str = "data"
    rationale_dir: str = "output/rationale"
    rationale_model: str = "gemini-2.5-flash"
    use_translation: str = "none"
    translation_reasoning: str = "none"
    use_morph: str = "none"
    morph_resource: str = "none"
    morph_reasoning: str = "none"
    use_dict: bool = False
    num_rationales: int = 8
    heldout_size: int = 20
    seed: int = 0

    def validate(self) -> None:
        if self.use_translation not in (*TRANSLATION_RESOURCES, "none"):
            raise ValueError(
                f"--use_translation must be one of {(*TRANSLATION_RESOURCES, 'none')}, got {self.use_translation!r}"
            )
        if self.translation_reasoning not in TRANSLATION_REASONING_OPTIONS:
            raise ValueError(f"--translation_reasoning must be one of {TRANSLATION_REASONING_OPTIONS}")
        if (self.use_translation == "none") != (self.translation_reasoning == "none"):
            raise ValueError(
                "--translation_reasoning must be 'none' if and only if --use_translation is 'none'"
            )

        if self.use_morph not in MORPH_TASK_OPTIONS:
            raise ValueError(f"use_morph must be one of {MORPH_TASK_OPTIONS}")
        if self.morph_resource not in MORPH_RESOURCE_OPTIONS:
            raise ValueError(f"morph_resource must be one of {MORPH_RESOURCE_OPTIONS}")
        if self.morph_reasoning not in TRANSLATION_REASONING_OPTIONS:
            raise ValueError(f"morph_reasoning must be one of {TRANSLATION_REASONING_OPTIONS}")
        if self.use_morph == "none":
            if self.morph_resource != "none" or self.morph_reasoning != "none":
                raise ValueError(
                    "morph_resource and morph_reasoning must both be 'none' when use_morph is 'none'"
                )
        elif self.morph_reasoning == "none":
            raise ValueError("morph_reasoning must be yes/no/both when use_morph is not 'none'")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# -----------------------------
# Rationale file resolution
# -----------------------------


def slugify_model(model: str) -> str:
    return model.split("/")[-1].lower().replace(".", "_").replace("-", "_")


def get_rationale_path(
    rationale_dir: str,
    split: str,
    language: str,
    mode: str,
    resource: str,
    model: str,
    thinking: bool,
) -> Path:
    """Match the filename and directory produced by generate_rationales.py."""
    thinking_slug = "thinking" if thinking else "nothinking"
    filename = f"{mode}_{resource}__{slugify_model(model)}__{thinking_slug}.jsonl"
    return Path(rationale_dir) / split / language / filename


def get_rationale_paths(
    rationale_dir: str,
    split: str,
    language: str,
    mode: str,
    resource: str,
    model: str,
    thinking: bool,
) -> List[Path]:
    """Return the merged rationale file, or all complete shards for the same setting."""
    exact_path = get_rationale_path(rationale_dir, split, language, mode, resource, model, thinking)
    if exact_path.exists() and exact_path.stat().st_size > 0:
        return [exact_path]

    prefix = exact_path.name.removesuffix(".jsonl") + "__shard-"
    shard_paths = [path for path in exact_path.parent.glob(f"{prefix}*-of-*.jsonl") if path.is_file()]
    if not shard_paths:
        return [exact_path]

    shards = []
    totals = set()
    for path in shard_paths:
        match = re.match(rf"^{re.escape(prefix)}(?P<index>\d+)-of-(?P<total>\d+)\.jsonl$", path.name)
        if match is None:
            continue
        index = int(match.group("index"))
        total = int(match.group("total"))
        totals.add(total)
        shards.append((index, total, path))

    if len(totals) != 1:
        raise ValueError(f"Found multiple shard counts for {prefix!r}: {sorted(totals)}")
    total = totals.pop()
    by_index = {}
    for index, shard_total, path in shards:
        if shard_total != total:
            raise ValueError(f"Shard {path.name} does not match expected shard count {total}")
        if index in by_index:
            raise ValueError(f"Duplicate shard index {index} for {prefix!r}")
        by_index[index] = path

    missing = [index for index in range(total) if index not in by_index]
    if missing:
        preview = ", ".join(str(index) for index in missing[:10])
        suffix = ", ..." if len(missing) > 10 else ""
        raise FileNotFoundError(
            f"Missing rationale shard(s) {preview}{suffix} for {prefix!r}; "
            f"expected {total} shards"
        )

    return [by_index[index] for index in range(total)]


# -----------------------------
# Tokenization
# -----------------------------


def tokenize_and_mask(prompt, completion, tokenizer, do_reasoning_loss):
    def chat_to_string(chat):
        return tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=False)

    if do_reasoning_loss:
        assistant_prefix = "<|im_start|>assistant\n<think>\n"
    else:
        assert not completion.get("reasoning_content")
        assistant_prefix = "<|im_start|>assistant\n<think>\n\n</think>\n\n"

    masked_part = tokenizer(chat_to_string(prompt) + assistant_prefix)["input_ids"]
    input_ids = tokenizer(chat_to_string(prompt + [completion]))["input_ids"]

    labels = [-100] * len(masked_part) + input_ids[len(masked_part) :]
    return {"input_ids": input_ids, "labels": labels}


def tokenize_rationale_row(example, tokenizer, with_reasoning: bool):
    """Tokenize one rationale row; with_reasoning=False strips the reasoning from the SFT target."""
    prompt = [
        {"role": "system", "content": ""},
        {"role": "user", "content": example["user"]},
    ]
    if with_reasoning:
        completion = {
            "role": "assistant",
            "content": example["assistant"],
            "reasoning_content": example["reasoning"],
        }
    else:
        completion = {"role": "assistant", "content": example["assistant"]}

    return tokenize_and_mask(prompt, completion, tokenizer, with_reasoning)


def load_rationale_rows(
    path: Path,
    tokenizer,
    reasoning: str,
    num_rationales: int,
) -> List[Dict[str, Any]]:
    """Load one rationale file and tokenize its rows.

    reasoning="yes": keep the reasoning in the SFT target.
    reasoning="no": SFT target is the bare answer (no reasoning).
    reasoning="both": the "yes" rows plus duplicated rows with the reasoning
        stripped; stripped duplicates are deduped by (prompt, answer) because
        several rationales of the same source collapse to identical rows.
    """
    grouped: Dict[str, List[dict]] = defaultdict(list)
    for row in load_jsonl(str(path)):
        grouped[row["user"]].append(row)

    rows = []
    stripped_seen: Set[Tuple[str, str]] = set()
    for source_rows in grouped.values():
        for row in source_rows[:num_rationales]:
            if reasoning in ("yes", "both"):
                rows.append(tokenize_rationale_row(row, tokenizer, True))
            if reasoning == "no":
                rows.append(tokenize_rationale_row(row, tokenizer, False))
            if reasoning == "both":
                key = (row["user"], row["assistant"])
                if key not in stripped_seen:
                    stripped_seen.add(key)
                    rows.append(tokenize_rationale_row(row, tokenizer, False))
    return rows


# -----------------------------
# Individual data sources
# -----------------------------


def load_translation_rows(
    config: DatasetConfig, tokenizer, split: str, loaded_files: List[str]
) -> List[Dict[str, Any]]:
    # reasoning="both" reads only the thinking file; the no-reasoning
    # duplicates are derived from it (see load_rationale_rows).
    thinking = config.translation_reasoning != "no"
    paths = get_rationale_paths(
        config.rationale_dir,
        split,
        config.language,
        "translation",
        config.use_translation,
        config.rationale_model,
        thinking,
    )
    loaded_files.extend(str(path) for path in paths)

    rows = []
    for path in paths:
        rows.extend(load_rationale_rows(path, tokenizer, config.translation_reasoning, config.num_rationales))
    return rows


def load_morph_rows(
    config: DatasetConfig, tokenizer, split: str, loaded_files: List[str]
) -> List[Dict[str, Any]]:
    rows = []
    # reasoning="both" reads only the thinking file; the no-reasoning
    # duplicates are derived from it (see load_rationale_rows).
    thinking = config.morph_reasoning != "no"
    for mode in MORPH_TASKS[config.use_morph]:
        paths = get_rationale_paths(
            config.rationale_dir,
            split,
            config.language,
            mode,
            config.morph_resource,
            config.rationale_model,
            thinking,
        )
        loaded_files.extend(str(path) for path in paths)
        for path in paths:
            rows += load_rationale_rows(path, tokenizer, config.morph_reasoning, config.num_rationales)
    return rows


def get_dict_task_rows(language: str, tokenizer, wordlist_data) -> List[Dict[str, Any]]:
    def clean(text):
        return re.sub(r"[*=-]", "", text)

    rows = []
    for word, translations in wordlist_data.get(f"e{language[0]}", {}).items():
        prompt = [
            {"role": "system", "content": ""},
            {"role": "user", "content": f"How do you say '{word}' in {language.capitalize()}?"},
        ]
        completion = {"role": "assistant", "content": clean(translations)}
        rows.append(tokenize_and_mask(prompt, completion, tokenizer, False))

    for word, (pos, translations) in wordlist_data.get(f"{language[0]}e", {}).items():
        prompt = [
            {"role": "system", "content": f""},
            {"role": "user", "content": f"What does the {language.capitalize()} word '{clean(word)}' mean?"},
        ]
        completion = {"role": "assistant", "content": translations}
        rows.append(tokenize_and_mask(prompt, completion, tokenizer, False))
    return rows


# -----------------------------
# Dataset assembly
# -----------------------------


def build_datasets(
    config: DatasetConfig,
    tokenizer,
    log: Callable[..., None] = lambda *values: None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """Build tokenized training and heldout rows.

    Returns (train_rows, heldout_rows, stats) where stats records the
    per-source row counts and the rationale files that were loaded.
    """
    config.validate()

    loaded_files: List[str] = []
    train_rows: List[Dict[str, Any]] = []
    heldout_rows: List[Dict[str, Any]] = []
    stats: Dict[str, Any] = {"loaded_files": loaded_files}

    if config.use_translation != "none":
        for split, rows in (("train", train_rows), ("heldout", heldout_rows)):
            new_rows = load_translation_rows(config, tokenizer, split, loaded_files)
            rows += new_rows
            stats[f"translation_{split}_rows"] = len(new_rows)
        log(f"Number of training rows after adding translation rationales: {len(train_rows)}")

    if config.use_morph != "none":
        for split, rows in (("train", train_rows), ("heldout", heldout_rows)):
            new_rows = load_morph_rows(config, tokenizer, split, loaded_files)
            rows += new_rows
            stats[f"morph_{split}_rows"] = len(new_rows)
        log(f"Number of training rows after adding morph rationales: {len(train_rows)}")

    if config.use_dict:
        wordlist_data = load_json(Path(config.data_dir) / config.language / "wordlist.json")
        dict_rows = get_dict_task_rows(config.language, tokenizer, wordlist_data)
        train_rows += dict_rows
        stats["dict_train_rows"] = len(dict_rows)
        log(f"Number of training rows after adding dict task: {len(train_rows)}")

    stats["total_train_rows"] = len(train_rows)
    stats["total_heldout_rows"] = len(heldout_rows)
    return train_rows, heldout_rows, stats
