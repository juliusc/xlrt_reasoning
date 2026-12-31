"""Reusable helpers for running chat models with the local vLLM Python API."""

from __future__ import annotations

import os
import re
from typing import Any, Sequence


QWEN35_NATIVE_CONTEXT_LEN = 262_144
QWEN4_MIN_VLLM_VERSION = "0.36.0"

# None-valued constructor/CLI arguments are resolved from these defaults when
# sampling starts. This preserves the historical defaults for existing models
# while allowing newer model families to use their recommended settings.
DEFAULT_SAMPLING_KWARGS = {
    "temperature": 1.0,
    "top_p": 0.95,
    "top_k": 20,
    "min_p": 0.0,
    "presence_penalty": 1.5,
    "repetition_penalty": 1.0,
}


def is_qwen4_model(model_name: str) -> bool:
    """Return whether a model ID or local path identifies a Qwen4 model."""
    return "qwen4" in model_name.lower()


def get_sampling_defaults(model_name: str, thinking: bool) -> dict[str, Any]:
    """Return recommended sampling defaults for a model and thinking mode."""
    defaults = dict(DEFAULT_SAMPLING_KWARGS)
    if is_qwen4_model(model_name):
        if thinking:
            defaults["presence_penalty"] = 0.0
        else:
            defaults.update(
                {
                    "temperature": 0.7,
                    "top_p": 0.8,
                    "presence_penalty": 1.5,
                }
            )
    return defaults


def _get_model_llm_kwargs(model_name: str) -> dict[str, Any]:
    """Return safe engine defaults for text-only generation by model family."""
    if not is_qwen4_model(model_name):
        return {}
    return {
        "trust_remote_code": True,
        "language_model_only": True,
        "enable_prefix_caching": True,
        # FP8 works on Hopper and newer GPUs. NVFP4 can be enabled manually on
        # supported Blackwell hardware, but is not a portable model default.
        "kv_cache_dtype": "fp8",
        "attention_config": {"indexer_kv_dtype": "auto"},
        # Keep the 20B n-gram embedding table off the GPU by default.
        "engram_config": {"cpu_offload": True},
    }


def _validate_vllm_version(model_name: str) -> None:
    if not is_qwen4_model(model_name):
        return
    from importlib.metadata import version

    from packaging.version import Version

    installed_version = version("vllm")
    if Version(installed_version) < Version(QWEN4_MIN_VLLM_VERSION):
        raise RuntimeError(
            f"Qwen4 requires vLLM >= {QWEN4_MIN_VLLM_VERSION}; "
            f"found {installed_version}. Run `pixi update vllm` and reinstall the environment."
        )


QueryResult = tuple[
    tuple[str | None, ...],
    tuple[str | None, ...],
    tuple[str | None, ...],
]


def _strip_turn_end(output: str) -> str:
    if output.endswith("<|im_end|>"):
        return output[:-10]
    return output


def parse_reasoning_output(output: str) -> tuple[str, str] | None:
    """Split a thinking completion into reasoning and final response text."""
    if "</think>" not in output:
        return None
    match = re.search(r"(.*?)</think>\s*(.*)", output, re.DOTALL)
    if match is None:
        return None
    reasoning, text = match.groups()
    return reasoning, _strip_turn_end(text)


def apply_chat_template_ids(
    tokenizer: Any,
    messages: list[dict[str, Any]],
    thinking: bool,
) -> list[int]:
    """Apply a chat template and return the flat token-ID list vLLM expects.

    Processor-based multimodal tokenizers can return a BatchEncoding instead of
    a plain list. Its attention mask is not needed for TokensPrompt.
    """
    encoded = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=thinking,
    )
    if not isinstance(encoded, list):
        encoded = encoded["input_ids"]
    if encoded and isinstance(encoded[0], list):
        encoded = encoded[0]
    return encoded


def _special_token_id(tokenizer: Any, token: str) -> int | None:
    token_id = tokenizer.convert_tokens_to_ids(token)
    unk_token_id = getattr(tokenizer, "unk_token_id", None)
    if token_id is not None and token_id != unk_token_id:
        return token_id

    encoded = tokenizer(token, add_special_tokens=False)["input_ids"]
    if len(encoded) == 1 and encoded[0] != unk_token_id:
        return encoded[0]
    return None


def _turn_end_token_id(tokenizer: Any) -> int | None:
    return _special_token_id(tokenizer, "<|im_end|>")


def _think_end_token_id(tokenizer: Any) -> int | None:
    return _special_token_id(tokenizer, "</think>")


def _qwen35_yarn_overrides(max_model_len: int) -> dict[str, Any]:
    """Return Qwen 3.5 YaRN settings scaled to the requested context length."""
    return {
        "text_config": {
            "rope_parameters": {
                "mrope_interleaved": True,
                "mrope_section": [11, 11, 10],
                "rope_type": "yarn",
                "rope_theta": 10_000_000,
                "partial_rotary_factor": 0.25,
                "factor": max_model_len / QWEN35_NATIVE_CONTEXT_LEN,
                "original_max_position_embeddings": QWEN35_NATIVE_CONTEXT_LEN,
            }
        }
    }


class LocalVLLM:
    """A reusable local vLLM client with batched chat-template generation.

    vLLM is imported lazily so API-only users do not need to initialize it. Set
    enable_lora=True to pass LoRARequest objects to run_batch or generate later.
    """

    def __init__(
        self,
        model_name: str,
        *,
        num_samples: int = 1,
        temperature: float | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
        min_p: float | None = None,
        presence_penalty: float | None = None,
        repetition_penalty: float | None = None,
        max_tokens: int = 2048,
        max_preoutput_len: int = 200_000 - 1024,
        max_model_len: int = 200_000,
        seed: int = 0,
        dtype: str = "auto",
        tensor_parallel_size: int | None = None,
        gpu_memory_utilization: float = 0.9,
        enable_lora: bool = False,
        max_lora_rank: int = 64,
    ) -> None:
        if num_samples < 1:
            raise ValueError("num_samples must be at least one")
        if max_tokens < 1:
            raise ValueError("max_tokens must be at least one")
        if max_preoutput_len < 1:
            raise ValueError("max_preoutput_len must be at least one")

        # The pre-output limit covers the prompt and thinking. Keep enough
        # total context for the forced </think> token and at least one output token.
        if max_preoutput_len + 2 > max_model_len:
            raise ValueError(
                f"max_preoutput_len ({max_preoutput_len:,}) leaves no room for "
                f"</think> and an output token within max_model_len ({max_model_len:,})"
            )

        if tensor_parallel_size is None:
            import torch

            tensor_parallel_size = torch.cuda.device_count()
            if tensor_parallel_size == 0:
                raise RuntimeError("No CUDA GPUs are visible to the local vLLM client")
            print(f"Using all {tensor_parallel_size} visible CUDA GPU(s) for tensor parallelism")
        elif tensor_parallel_size < 1:
            raise ValueError("tensor_parallel_size must be at least one")

        model_id = model_name.lower().replace("_", ".")
        extend_qwen35 = "qwen3.5" in model_id and max_model_len > QWEN35_NATIVE_CONTEXT_LEN
        if extend_qwen35:
            os.environ["VLLM_ALLOW_LONG_MAX_MODEL_LEN"] = "1"

        from vllm import LLM, SamplingParams

        _validate_vllm_version(model_name)

        self.model_name = model_name
        self.num_samples = num_samples
        self._max_preoutput_len = max_preoutput_len
        self._max_model_len = max_model_len
        self._sampling_params_cls = SamplingParams

        llm_kwargs: dict[str, Any] = {
            "model": model_name,
            "max_model_len": max_model_len,
            "dtype": dtype,
            "tensor_parallel_size": tensor_parallel_size,
            "gpu_memory_utilization": gpu_memory_utilization,
            "enable_lora": enable_lora,
        }
        llm_kwargs.update(_get_model_llm_kwargs(model_name))
        if enable_lora:
            llm_kwargs["max_lora_rank"] = max_lora_rank
        if extend_qwen35:
            llm_kwargs["hf_overrides"] = _qwen35_yarn_overrides(max_model_len)

        # The base model is loaded once; callers can swap LoRA requests per batch.
        self.llm = LLM(**llm_kwargs)
        self.tokenizer = self.llm.get_tokenizer()
        self._is_qwen = "qwen" in model_name.lower()
        self._think_end_token_id = _think_end_token_id(self.tokenizer) if self._is_qwen else None
        turn_end_token_id = _turn_end_token_id(self.tokenizer)
        stop_token_ids = [turn_end_token_id] if turn_end_token_id is not None else []

        self._sampling_kwargs = {
            "seed": seed,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
            "min_p": min_p,
            "presence_penalty": presence_penalty,
            "repetition_penalty": repetition_penalty,
            "stop_token_ids": stop_token_ids,
            # Preserve the stop token, matching the previous HF decoding path.
            "include_stop_str_in_output": True,
        }

    def _resolve_sampling_kwargs(
        self,
        thinking: bool,
        overrides: dict[str, Any] | None,
    ) -> dict[str, Any]:
        """Fill omitted sampling values, then apply explicit per-call overrides."""
        defaults = get_sampling_defaults(self.model_name, thinking)
        resolved = {
            key: self._sampling_kwargs[key]
            if self._sampling_kwargs[key] is not None
            else default
            for key, default in defaults.items()
        }
        resolved.update(overrides or {})
        return resolved

    def run_batch(
        self,
        messages_list: Sequence[list[dict[str, Any]]],
        thinking: bool,
        *,
        lora_request: Any | None = None,
        num_samples: int | None = None,
        sampling_kwargs: dict[str, Any] | None = None,
    ) -> list[Any]:
        """Run one batched vLLM call from chat messages."""
        if not messages_list:
            return []

        prompt_token_ids_list = [
            apply_chat_template_ids(self.tokenizer, messages, thinking)
            for messages in messages_list
        ]
        return self.run_prompt_ids(
            prompt_token_ids_list,
            lora_request=lora_request,
            num_samples=num_samples,
            thinking=thinking,
            sampling_kwargs=sampling_kwargs,
        )

    def run_prompt_ids(
        self,
        prompt_token_ids_list: Sequence[list[int]],
        *,
        lora_request: Any | None = None,
        num_samples: int | None = None,
        max_tokens_list: Sequence[int] | None = None,
        thinking: bool | None = None,
        sampling_kwargs: dict[str, Any] | None = None,
    ) -> list[Any]:
        """Run one batched vLLM call from explicit prompt token IDs.

        Prompts are grouped by their per-prompt max-token limit so differently
        sized pre-output budgets can remain batched.
        """
        if not prompt_token_ids_list:
            return []

        from vllm.inputs import TokensPrompt

        sample_count = self.num_samples if num_samples is None else num_samples
        if sample_count < 1:
            raise ValueError("num_samples must be at least one")
        if max_tokens_list is not None and len(max_tokens_list) != len(prompt_token_ids_list):
            raise ValueError("max_tokens_list must have one value per prompt")

        default_max_tokens = self._sampling_kwargs["max_tokens"]
        grouped_prompts: dict[int, list[tuple[int, Any]]] = {}
        for index, prompt_token_ids in enumerate(prompt_token_ids_list):
            prompt_max_tokens = (
                default_max_tokens
                if max_tokens_list is None
                else max_tokens_list[index]
            )
            if prompt_max_tokens < 1:
                raise ValueError("per-prompt max_tokens must be at least one")
            grouped_prompts.setdefault(prompt_max_tokens, []).append(
                (index, TokensPrompt(prompt_token_ids=prompt_token_ids))
            )

        outputs: list[Any] = [None] * len(prompt_token_ids_list)
        for prompt_max_tokens, indexed_prompts in grouped_prompts.items():
            sampling_params = self._sampling_params_cls(
                n=sample_count,
                **{
                    **self._sampling_kwargs,
                    **self._resolve_sampling_kwargs(
                        True if thinking is None else thinking,
                        sampling_kwargs,
                    ),
                    "max_tokens": prompt_max_tokens,
                },
            )
            grouped_outputs = self.llm.generate(
                [prompt for _, prompt in indexed_prompts],
                sampling_params,
                lora_request=lora_request,
                use_tqdm=False,
            )
            for (index, _), output in zip(indexed_prompts, grouped_outputs, strict=True):
                outputs[index] = output

        return outputs

    def _parse_reasoning_candidate(self, candidate: Any) -> tuple[str, str] | None:
        """Split a candidate at its think-end token, even if text decoding hid it.

        Qwen4 marks </think> as a special control token. vLLM's default text
        decoding can therefore omit the delimiter while retaining it in the
        generated token IDs. Decode the two spans independently so control
        tokens do not leak into the stored rationale or final response.
        """
        token_ids = getattr(candidate, "token_ids", None)
        if self._think_end_token_id is not None and token_ids:
            token_ids = list(token_ids)
            try:
                boundary = token_ids.index(self._think_end_token_id)
            except ValueError:
                pass
            else:
                reasoning = self.tokenizer.decode(
                    token_ids[:boundary],
                    skip_special_tokens=True,
                )
                text = self.tokenizer.decode(
                    token_ids[boundary + 1 :],
                    skip_special_tokens=True,
                )
                return reasoning, _strip_turn_end(text)
        return parse_reasoning_output(candidate.text)

    def _finished_because_max_tokens(self, candidate: Any, max_tokens: int) -> bool:
        finish_reason = getattr(candidate, "finish_reason", None)
        if finish_reason is not None:
            finish_reason_value = getattr(finish_reason, "value", finish_reason)
            return str(finish_reason_value).lower() == "length"

        # Older vLLM outputs may omit finish_reason; infer the same condition.
        token_ids = getattr(candidate, "token_ids", None)
        return token_ids is not None and len(token_ids) >= max_tokens

    def generate(
        self,
        messages_list: Sequence[list[dict[str, Any]]],
        thinking: bool,
        *,
        retry_without_thinking: bool = True,
        lora_request: Any | None = None,
        num_samples: int | None = None,
        sampling_kwargs: dict[str, Any] | None = None,
    ) -> list[QueryResult]:
        """Generate and parse candidates for every chat conversation.

        Qwen thinking candidates that exhaust max_tokens are resumed from their
        truncated reasoning by forcing </think> and decoding the final answer.
        Other unterminated thinking candidates are retried with thinking
        disabled when retry_without_thinking is true.
        """
        prompt_token_ids_list = [
            apply_chat_template_ids(self.tokenizer, messages, thinking)
            for messages in messages_list
        ]
        initial_max_tokens_list: list[int] | None = None
        if thinking:
            initial_max_tokens_list = []
            for prompt_token_ids in prompt_token_ids_list:
                prompt_tokens = len(prompt_token_ids)
                remaining_preoutput_tokens = self._max_preoutput_len - prompt_tokens
                if remaining_preoutput_tokens < 1:
                    raise ValueError(
                        f"Prompt contains {prompt_tokens:,} tokens, exceeding "
                        f"max_preoutput_len ({self._max_preoutput_len:,})"
                    )
                initial_max_tokens_list.append(
                    min(self._sampling_kwargs["max_tokens"], remaining_preoutput_tokens)
                )

        outputs = self.run_prompt_ids(
            prompt_token_ids_list,
            lora_request=lora_request,
            num_samples=num_samples,
            max_tokens_list=initial_max_tokens_list,
            thinking=thinking,
            sampling_kwargs=sampling_kwargs,
        )
        results: list[list[tuple[str | None, str | None, str | None] | None]] = [
            [None] * len(output.outputs) for output in outputs
        ]
        truncated_reasonings: list[str] = []
        truncated_locations: list[tuple[int, int]] = []
        truncated_prompt_token_ids: list[list[int]] = []
        retry_messages: list[list[dict[str, Any]]] = []
        retry_locations: list[tuple[int, int]] = []

        for prompt_index, output in enumerate(outputs):
            for sample_index, candidate in enumerate(output.outputs):
                text = candidate.text
                if not thinking:
                    results[prompt_index][sample_index] = (_strip_turn_end(text), None, None)
                    continue

                parsed = self._parse_reasoning_candidate(candidate)
                if parsed is not None:
                    reasoning, translation = parsed
                    results[prompt_index][sample_index] = (translation, reasoning, None)
                elif (
                    self._is_qwen
                    and thinking
                    and self._finished_because_max_tokens(
                        candidate,
                        initial_max_tokens_list[prompt_index],
                    )
                ):
                    if self._think_end_token_id is None:
                        raise RuntimeError("Qwen tokenizer does not expose a </think> token ID")
                    candidate_token_ids = getattr(candidate, "token_ids", None)
                    if not candidate_token_ids:
                        raise RuntimeError("Qwen length-stopped completion did not expose token IDs")

                    truncated_reasonings.append(text.strip())
                    truncated_locations.append((prompt_index, sample_index))
                    truncated_prompt_token_ids.append(
                        [
                            *prompt_token_ids_list[prompt_index],
                            *candidate_token_ids,
                            self._think_end_token_id,
                        ]
                    )
                elif retry_without_thinking:
                    retry_locations.append((prompt_index, sample_index))
                    retry_messages.append(messages_list[prompt_index])
                else:
                    results[prompt_index][sample_index] = (
                        None,
                        None,
                        "Reasoning did not terminate within max_tokens.",
                    )

        if truncated_prompt_token_ids:
            continuation_max_tokens_list = []
            for prompt_token_ids in truncated_prompt_token_ids:
                remaining_output_tokens = self._max_model_len - len(prompt_token_ids)
                if remaining_output_tokens < 1:
                    raise ValueError(
                        f"Continuation prompt contains {len(prompt_token_ids):,} tokens, "
                        f"leaving no room within max_model_len ({self._max_model_len:,})"
                    )
                continuation_max_tokens_list.append(
                    min(self._sampling_kwargs["max_tokens"], remaining_output_tokens)
                )
            continuation_outputs = self.run_prompt_ids(
                truncated_prompt_token_ids,
                lora_request=lora_request,
                num_samples=1,
                max_tokens_list=continuation_max_tokens_list,
                thinking=thinking,
                sampling_kwargs=sampling_kwargs,
            )
            for (prompt_index, sample_index), reasoning, output in zip(
                truncated_locations,
                truncated_reasonings,
                continuation_outputs,
                strict=True,
            ):
                results[prompt_index][sample_index] = (
                    _strip_turn_end(output.outputs[0].text).strip(),
                    reasoning,
                    None,
                )

        if retry_messages:
            retry_outputs = self.run_batch(
                retry_messages,
                False,
                lora_request=lora_request,
                num_samples=1,
                sampling_kwargs=sampling_kwargs,
            )
            for (prompt_index, sample_index), output in zip(retry_locations, retry_outputs, strict=True):
                results[prompt_index][sample_index] = (
                    _strip_turn_end(output.outputs[0].text),
                    None,
                    None,
                )

        query_results = []
        for generations in results:
            if any(generation is None for generation in generations):
                raise RuntimeError("A generation result was not populated")
            completed = [generation for generation in generations if generation is not None]
            query_results.append(
                (
                    tuple(generation[0] for generation in completed),
                    tuple(generation[1] for generation in completed),
                    tuple(generation[2] for generation in completed),
                )
            )
        return query_results
