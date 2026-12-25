from __future__ import annotations

import hashlib
import json
import re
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
) -> tuple[Path, str, str]:
    """Return a collision-free run directory, run ID, and full run hash.

    The run ID is a short prefix of the full hash. If an existing directory has
    the same prefix but a different full hash, the prefix is lengthened until
    it identifies the run uniquely.
    """
    parent_dir = Path(parent_dir)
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

        run_dir.mkdir(parents=True, exist_ok=True)
        marker_path = run_dir / RUN_HASH_MARKER
        if not marker_path.exists():
            marker_path.write_text(full_hash + "\n", encoding="utf-8")
        return run_dir, run_id, full_hash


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