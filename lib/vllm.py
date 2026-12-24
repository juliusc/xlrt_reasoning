"""Reusable helpers for running chat models with the local vLLM Python API."""

from __future__ import annotations

import os
import re
from typing import Any, Sequence


QWEN35_NATIVE_CONTEXT_LEN = 262_144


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


def _turn_end_token_id(tokenizer: Any) -> int | None:
    token_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    unk_token_id = getattr(tokenizer, "unk_token_id", None)
    if token_id is not None and token_id != unk_token_id:
        return token_id

    encoded = tokenizer("<|im_end|>", add_special_tokens=False)["input_ids"]
    if len(encoded) == 1 and encoded[0] != unk_token_id:
        return encoded[0]
    return None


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
        temperature: float = 1.0,
        top_p: float = 0.95,
        top_k: int | None = None,
        min_p: float | None = None,
        presence_penalty: float | None = None,
        repetition_penalty: float | None = None,
        max_tokens: int = 2048,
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

        self.model_name = model_name
        self.num_samples = num_samples
        self._sampling_params_cls = SamplingParams

        llm_kwargs: dict[str, Any] = {
            "model": model_name,
            "max_model_len": max_model_len,
            "dtype": dtype,
            "tensor_parallel_size": tensor_parallel_size,
            "gpu_memory_utilization": gpu_memory_utilization,
            "enable_lora": enable_lora,
        }
        if enable_lora:
            llm_kwargs["max_lora_rank"] = max_lora_rank
        if extend_qwen35:
            llm_kwargs["hf_overrides"] = _qwen35_yarn_overrides(max_model_len)

        # The base model is loaded once; callers can swap LoRA requests per batch.
        self.llm = LLM(**llm_kwargs)
        self.tokenizer = self.llm.get_tokenizer()
        turn_end_token_id = _turn_end_token_id(self.tokenizer)
        stop_token_ids = [turn_end_token_id] if turn_end_token_id is not None else []

        self._sampling_kwargs = {
            "seed": seed,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "stop_token_ids": stop_token_ids,
            # Preserve the stop token, matching the previous HF decoding path.
            "include_stop_str_in_output": True,
        }
        if top_k is not None:
            self._sampling_kwargs["top_k"] = top_k
        if min_p is not None:
            self._sampling_kwargs["min_p"] = min_p
        if presence_penalty is not None:
            self._sampling_kwargs["presence_penalty"] = presence_penalty
        if repetition_penalty is not None:
            self._sampling_kwargs["repetition_penalty"] = repetition_penalty

    def run_batch(
        self,
        messages_list: Sequence[list[dict[str, Any]]],
        thinking: bool,
        *,
        lora_request: Any | None = None,
        num_samples: int | None = None,
    ) -> list[Any]:
        """Run one batched vLLM call and return its unmodified outputs."""
        if not messages_list:
            return []

        from vllm.inputs import TokensPrompt

        sample_count = self.num_samples if num_samples is None else num_samples
        if sample_count < 1:
            raise ValueError("num_samples must be at least one")

        prompts = [
            TokensPrompt(prompt_token_ids=apply_chat_template_ids(self.tokenizer, messages, thinking))
            for messages in messages_list
        ]
        sampling_params = self._sampling_params_cls(
            n=sample_count,
            **self._sampling_kwargs,
        )
        return self.llm.generate(
            prompts,
            sampling_params,
            lora_request=lora_request,
            use_tqdm=False,
        )

    def generate(
        self,
        messages_list: Sequence[list[dict[str, Any]]],
        thinking: bool,
        *,
        retry_without_thinking: bool = True,
        lora_request: Any | None = None,
    ) -> list[QueryResult]:
        """Generate and parse candidates for every chat conversation.

        If a thinking completion never reaches </think>, that candidate is
        retried with thinking disabled. Retries are collected into one batch.
        """
        outputs = self.run_batch(
            messages_list,
            thinking,
            lora_request=lora_request,
        )
        results: list[list[tuple[str | None, str | None, str | None] | None]] = [
            [None] * len(output.outputs) for output in outputs
        ]
        retry_messages: list[list[dict[str, Any]]] = []
        retry_locations: list[tuple[int, int]] = []

        for prompt_index, output in enumerate(outputs):
            for sample_index, candidate in enumerate(output.outputs):
                text = candidate.text
                if not thinking:
                    results[prompt_index][sample_index] = (_strip_turn_end(text), None, None)
                    continue

                parsed = parse_reasoning_output(text)
                if parsed is not None:
                    reasoning, translation = parsed
                    results[prompt_index][sample_index] = (translation, reasoning, None)
                elif retry_without_thinking:
                    retry_locations.append((prompt_index, sample_index))
                    retry_messages.append(messages_list[prompt_index])
                else:
                    results[prompt_index][sample_index] = (
                        None,
                        None,
                        "Reasoning did not terminate within max_tokens.",
                    )

        if retry_messages:
            retry_outputs = self.run_batch(
                retry_messages,
                False,
                lora_request=lora_request,
                num_samples=1,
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
