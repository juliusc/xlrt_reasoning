from __future__ import annotations

import hashlib
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional
from collections import OrderedDict

import yaml

# -----------------------------
# CPRINT
# -----------------------------


class BC:
    HEADER = "\033[95m"
    OKBLUE = "\033[94m"
    OKCYAN = "\033[96m"
    OKGREEN = "\033[92m"
    WARNING = "\033[93m"
    FAIL = "\033[91m"
    ENDC = "\033[0m"
    BOLD = "\033[1m"
    UNDERLINE = "\033[4m"


def get_colour_from_name(colour_name, default="none"):
    colour_name = colour_name.strip().lower()

    friendly_mapping = {
        "purple": BC.HEADER,
        "blue": BC.OKBLUE,
        "green": BC.OKCYAN,
        "yellow": BC.OKGREEN,
        "orange": BC.WARNING,
        "red": BC.FAIL,
        "bold": BC.BOLD,
        "none": BC.ENDC,
    }

    if colour_name in friendly_mapping:
        return friendly_mapping[colour_name]
    else:
        return friendly_mapping[default]


def cprint(text, colour_name, end=None):
    colour = get_colour_from_name(colour_name)
    print(f"{colour}{text}{BC.ENDC}", end=end)


# -----------------------------
# YAML I/O
# -----------------------------


def load_yaml(fpath: str) -> dict:
    fpath = Path(fpath)
    with fpath.open("r") as f:
        return yaml.safe_load(f)


# -----------------------------
# JSON/L I/O
# -----------------------------


def load_json(fpath: str) -> dict:
    fpath = Path(fpath)
    with fpath.open("r") as f:
        return json.load(f)


def load_jsonl(path: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def output_jsonl(path: str, rows: Iterable[Dict[str, Any]], append: bool = False) -> None:
    mode = "a" if append else "w"
    with open(path, mode, encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def safe_json_loads(text: str) -> Optional[Any]:
    """
    Robustly parse JSON that the agent returns. Tries json, then json5 if installed.
    Returns parsed object or None.
    """
    if not isinstance(text, str) or not text.strip():
        return None
    t = text.strip()

    try:
        return json.loads(t)
    except Exception:
        pass

    # Try json5 (often used by Qwen-Agent examples/tools)
    try:
        import json5  # type: ignore

        return json5.loads(t)
    except Exception:
        return None


# -----------------------------
# Directory management for model training experiments
# -----------------------------

RUN_HASH_VERSION = 1
RUN_HASH_MARKER = ".run_hash"


def hash_run_config(run_config: Dict[str, Any]) -> str:
    """Return the full deterministic hash for a run configuration."""
    payload = {
        "version": RUN_HASH_VERSION,
        "config": run_config,
    }
    serialized = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        default=str,
    )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def read_run_hash(run_dir: str | Path) -> Optional[str]:
    """Read the full hash recorded for an existing run, if available."""
    run_dir = Path(run_dir)
    marker_path = run_dir / RUN_HASH_MARKER
    if marker_path.exists():
        return marker_path.read_text(encoding="utf-8").strip() or None

    config_path = run_dir / "dataset_config.yaml"
    if config_path.exists():
        config = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
        run_hash = config.get("run_hash") or config.get("args", {}).get("run_hash")
        if isinstance(run_hash, str) and run_hash:
            return run_hash
    return None


def resolve_run_directory(
    run_config: Dict[str, Any],
    parent_dir: str | Path,
    prefix_length: int = 12,
    create: bool = True,
) -> tuple[Path, str, str]:
    """Return a collision-free run directory, run ID, and full run hash.

    The run ID is a short prefix of the full hash. If an existing directory has
    the same prefix but a different full hash, the prefix is lengthened until
    it identifies the run uniquely.
    """
    parent_dir = Path(parent_dir)
    if create:
        parent_dir.mkdir(parents=True, exist_ok=True)
    full_hash = hash_run_config(run_config)
    prefix_length = max(1, min(prefix_length, len(full_hash)))

    while True:
        if prefix_length > len(full_hash):
            raise RuntimeError(
                "Could not find a unique run-hash prefix; the full hashes differ"
            )
        run_id = full_hash[:prefix_length]
        run_dir = parent_dir / run_id
        stored_hash = read_run_hash(run_dir) if run_dir.exists() else None

        if run_dir.exists() and stored_hash is None and any(run_dir.iterdir()):
            # Unknown contents under the short prefix; do not claim it.
            prefix_length += 4
            continue
        if stored_hash is not None and stored_hash != full_hash:
            prefix_length += 4
            continue

        if create:
            run_dir.mkdir(parents=True, exist_ok=True)
            marker_path = run_dir / RUN_HASH_MARKER
            if not marker_path.exists():
                marker_path.write_text(full_hash + "\n", encoding="utf-8")
        return run_dir, run_id, full_hash


def resolve_training_run_directory(
    config: Any,
    work_dir: str | Path,
    model_name: str,
    num_train_epochs: int,
    debug: bool,
    *,
    create: bool = True,
) -> tuple[Path, str, str]:
    """Resolve a training run using the same hash inputs as training/evaluation."""
    effective_epochs = 1 if debug else num_train_epochs
    run_hash_config = config.to_dict()
    # rationale_dir is derived from work_dir and is not part of the run identity.
    run_hash_config.pop("rationale_dir", None)
    run_hash_config.update(
        {
            "model_name": model_name,
            "num_train_epochs": effective_epochs,
            "debug": debug,
        }
    )
    return resolve_run_directory(
        run_hash_config,
        Path(work_dir) / "model" / config.language,
        create=create,
    )


# -----------------------------
# Experiment output paths
# -----------------------------


def slugify_model(model: str) -> str:
    return model.rstrip("/").split("/")[-1].lower().replace(".", "_").replace("-", "_")


def get_finetuned_output_path(
    output_root: str | Path,
    split: str,
    language: str,
    langpair: str,
    model_dir: str | Path,
    checkpoint: str | Path,
    resource: str,
    thinking: bool,
    sampling: str,
) -> Path:
    mode = "thinking" if thinking else "nothinking"
    filename = (
        f"{Path(model_dir).name}_{Path(checkpoint).name}_{resource}_{mode}_{sampling}.jsonl"
    )
    return Path(output_root) / split / language / langpair / filename


def get_icl_output_path(
    output_dir: str | Path,
    language: str,
    language_pair: str,
    model: str,
    resource: str,
    thinking: bool,
    sampling: str,
) -> Path:
    model_name = model.rstrip("/").split("/")[-1]
    if model_name.lower().startswith("qwen"):
        model_str = "qwen"
    elif model.startswith("gemini"):
        model_str = "gemini"
    else:
        model_str = slugify_model(model)
    thinking_str = "thinking" if thinking else "nothinking"
    filename = f"{model_str}_{resource}_{thinking_str}_{sampling}.jsonl"
    return Path(output_dir) / language / language_pair / filename


def get_rationale_output_path(
    output_dir: str | Path,
    mode: str,
    resource_name: str,
    model: str,
    thinking: bool,
    shard_index: int | None = None,
    num_shards: int = 1,
) -> Path:
    thinking_slug = "thinking" if thinking else "nothinking"
    filename = f"{mode}_{resource_name}__{slugify_model(model)}__{thinking_slug}"
    if num_shards > 1:
        filename += f"__shard-{shard_index:05d}-of-{num_shards:05d}"
    return Path(output_dir) / f"{filename}.jsonl"


# -----------------------------
# Lightweight completion verification
# -----------------------------


@dataclass
class VerificationResult:
    path: Path
    expected: float
    actual: float
    complete: bool
    detail: str = "rows"


def _format_count(value: float) -> str:
    return str(int(value)) if value == int(value) else f"{value:.3f}".rstrip("0").rstrip(".")


def finish_verification(results: list[VerificationResult]) -> int:
    """Print per-output status and return 0 for complete, or 1 when work remains."""
    for result in results:
        status = "COMPLETE" if result.complete else "INCOMPLETE"
        counts = f"{_format_count(result.actual)}/{_format_count(result.expected)}"
        print(
            f"{status} {result.path} | {result.detail}={counts}",
            file=sys.stderr,
        )
    complete_count = sum(result.complete for result in results)
    incomplete_count = len(results) - complete_count
    print(
        f"VERIFICATION SUMMARY: complete={complete_count} incomplete={incomplete_count}",
        file=sys.stderr,
    )
    return 1 if incomplete_count else 0


def report_verification_error(error: Exception) -> int:
    print(f"VERIFICATION ERROR: {error}", file=sys.stderr)
    return 2


def verify_jsonl_ids(path: str | Path, expected_ids: Iterable[Any]) -> VerificationResult:
    """Check that a prediction JSONL contains every expected example ID."""
    path = Path(path)
    print(f"VERIFYING {path}", file=sys.stderr)
    expected_ids = list(expected_ids)
    expected_set = set(expected_ids)
    if not path.exists():
        return VerificationResult(path, len(expected_set), 0, False)
    rows = load_jsonl(path)
    observed_ids = {row.get("id") for row in rows}
    actual = len(expected_set & observed_ids)
    return VerificationResult(path, len(expected_set), actual, expected_set <= observed_ids)


def verify_training_run(
    output_dir: str | Path,
    work_dir: str | Path,
    required_epochs: int,
) -> VerificationResult:
    """Find SLURM logs for a run and require the requested completed epoch."""
    output_dir = Path(output_dir)
    print(f"VERIFYING {output_dir}", file=sys.stderr)
    output_names = {str(output_dir), str(output_dir.resolve())}
    matching_logs = []
    log_root = Path(work_dir) / "logs"
    if log_root.exists():
        for log_path in log_root.rglob("*.log"):
            text = log_path.read_text(encoding="utf-8", errors="replace")
            if not any(name in text for name in output_names):
                continue
            epochs = [
                float(value)
                for value in re.findall(
                    r"(?:['\"]epoch['\"]|\bepoch)\s*[:=]\s*(\d+(?:\.\d+)?)",
                    text,
                )
            ]
            matching_logs.append((max(epochs, default=0.0), log_path))

    if not matching_logs:
        return VerificationResult(
            output_dir,
            required_epochs,
            0,
            False,
            detail="epochs",
        )

    actual, latest_log = max(matching_logs, key=lambda item: item[1].stat().st_mtime)
    return VerificationResult(
        output_dir,
        required_epochs,
        actual,
        actual >= required_epochs,
        detail=f"epochs (log={latest_log})",
    )


# -----------------------------
# API Keys
# -----------------------------


def load_api_key(provider: str, path: str = ".apikeys.yaml") -> dict:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"API keys file not found at {path}")

    with open(path, "r") as f:
        keys = yaml.safe_load(f)
        if provider not in keys:
            raise KeyError(f"API key for provider '{provider}' not found in {path}")

        return keys[provider]


# -----------------------------
# Dataset handling
# -----------------------------
def load_dataset(path: str, language: str) -> List[Dict[str, Any]]:
    examples = load_jsonl(path)

    if language.lower() == "kalamang":
        for example in examples:
            if "src" not in example and "seg" in example:
                example["src"] = re.sub(r"[-=∼]", "", example["seg"])

    return examples


def get_langpairs(language):
    if language.lower() == "kalamang":
        return ["ek", "ke"]
    elif language.lower() == "fwe":
        return ["ef", "fe"]
    elif language.lower() == "moloko":
        return ["em", "me"]
    elif language.lower() == "gyeli":
        return ["eg", "ge"]
    else:
        raise ValueError(f"Unknown language {language}")


def get_parallel_data(examples, language, to_eng):
    if to_eng:
        return [{"src": examples["src"], "tgt": examples["eng"]}]
    else:
        return [{"src": examples["eng"], "tgt": examples["src"]}]


def get_langs_from_langpair(langpair):
    if langpair == "ek":
        return ["English", "Kalamang"]
    elif langpair == "ke":
        return ["Kalamang", "English"]
    elif langpair == "ef":
        return ["English", "Fwe"]
    elif langpair == "fe":
        return ["Fwe", "English"]
    elif langpair == "em":
        return ["English", "Moloko"]
    elif langpair == "me":
        return ["Moloko", "English"]
    elif langpair == "eg":
        return ["English", "Gyeli"]
    elif langpair == "ge":
        return ["Gyeli", "English"]


def format_grammar_book(path):
    text = path.read_text(encoding="utf-8")
    return f"## Grammar Reference\n\n{text}"


def format_icl_examples(path, language, parallel_only=False):
    strs = []
    for ex in load_jsonl(path):
        if language == "kalamang" and "src" not in ex:
            ex["src"] = ex["seg"]
            del ex["seg"]

        new_ex = OrderedDict()
        if "src" in ex:
            new_ex[language] = ex["src"]
        if "seg" in ex and not parallel_only:
            new_ex["segmentation"] = ex["seg"]
        if "gloss" in ex and not parallel_only:
            new_ex["gloss"] = ex["gloss"]
        if "eng" in ex:
            new_ex["english"] = ex["eng"]

        if not parallel_only or (language in new_ex and "english" in new_ex):
            strs.append(json.dumps(new_ex))

    text = "\n".join(strs)
    return f"## Examples\n\n{text}"


def format_wordlist(path, langpair):
    data = json.loads(path.read_text(encoding="utf-8"))[langpair]
    lines = []
    for word, info in data.items():
        if len(info) >= 2:
            lines.append(f"{word} ({info[0]}): {info[1]}")
        elif len(info) == 1:
            lines.append(f"{word}: {info[0]}")
    return "\n".join(lines)


def prepare_examples_for_translation(examples, langpair):
    result = []
    for ex in examples:
        if langpair.endswith("e"):
            result.append({"id": ex["id"], "src": ex["src"], "tgt": ex["eng"]})
        else:
            result.append({"id": ex["id"], "src": ex["eng"], "tgt": ex["src"]})
    return result