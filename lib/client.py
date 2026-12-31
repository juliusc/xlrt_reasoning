"""A common prompt-based interface for Gemini and local vLLM clients."""

from __future__ import annotations

from typing import Sequence


QueryResult = tuple[
    tuple[str | None, ...],
    tuple[str | None, ...],
    tuple[str | None, ...],
]

DEFAULT_MAX_PREOUTPUT_LEN = 200000 - 1024
DEFAULT_MAX_MODEL_LEN = 200000
PROMPT_TOKEN_HEADROOM = 4096
CONTEXT_TOKEN_ALIGNMENT = 1024


def count_resource_tokens(resource: str, model_name: str) -> int:
    """Tokenize the resource without initializing the full vLLM engine."""
    from transformers import AutoTokenizer

    from .vllm import is_qwen4_model

    # Qwen4's reference tokenizer uses remote code and tiktoken. vLLM selects
    # the same tokenizer automatically from the model architecture.
    tokenizer_kwargs = {"trust_remote_code": True} if is_qwen4_model(model_name) else {}
    tokenizer = AutoTokenizer.from_pretrained(model_name, **tokenizer_kwargs)
    return len(tokenizer.encode(resource, add_special_tokens=False))


def calculate_local_context_lengths(
    resource_token_count: int,
    max_tokens: int,
    max_output_length: int,
) -> tuple[int, int]:
    """Return pre-output and total context limits sized for a local resource."""
    required_preoutput_len = resource_token_count + PROMPT_TOKEN_HEADROOM + max_tokens
    required_preoutput_len = (
        (required_preoutput_len + CONTEXT_TOKEN_ALIGNMENT - 1) // CONTEXT_TOKEN_ALIGNMENT
    ) * CONTEXT_TOKEN_ALIGNMENT
    max_preoutput_len = max(DEFAULT_MAX_PREOUTPUT_LEN, required_preoutput_len)
    max_model_len = max(
        DEFAULT_MAX_MODEL_LEN,
        max_preoutput_len + max_output_length,
    )
    return max_preoutput_len, max_model_len


class GeminiClient:
    def __init__(
        self,
        model_name: str,
        *,
        num_samples: int,
        temperature: float,
        top_p: float,
        max_tokens: int,
        thinking: bool,
        timeout: float,
    ) -> None:
        from lib import gemini, utils

        self._client = gemini.Gemini(
            api_key=utils.load_api_key("google"),
            model_name=model_name,
            num_samples=num_samples,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            thinking_budget=-1 if thinking else 0,
            timeout=timeout,
        )

    @property
    def num_samples(self) -> int:
        return self._client.num_samples

    @num_samples.setter
    def num_samples(self, value: int) -> None:
        self._client.num_samples = value

    def generate(self, prompts: Sequence[str]) -> list[QueryResult]:
        results = []
        for prompt in prompts:
            translations, reasonings, errors = self._client.query(prompt)
            results.append((tuple(translations), tuple(reasonings), tuple(errors)))
        return results


class VLLMClient:
    def __init__(
        self,
        model_name: str,
        *,
        num_samples: int,
        temperature: float | None,
        top_p: float | None,
        max_tokens: int,
        thinking: bool,
        max_preoutput_len: int,
        max_model_len: int,
        seed: int,
        tensor_parallel_size: int | None,
        gpu_memory_utilization: float,
        top_k: int | None = None,
        min_p: float | None = None,
        presence_penalty: float | None = None,
        repetition_penalty: float | None = None,
    ) -> None:
        from .vllm import LocalVLLM

        self._client = LocalVLLM(
            model_name=model_name,
            num_samples=num_samples,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            min_p=min_p,
            presence_penalty=presence_penalty,
            repetition_penalty=repetition_penalty,
            max_tokens=max_tokens,
            max_preoutput_len=max_preoutput_len,
            max_model_len=max_model_len,
            seed=seed,
            tensor_parallel_size=tensor_parallel_size,
            gpu_memory_utilization=gpu_memory_utilization,
        )
        self._thinking = thinking

    @property
    def num_samples(self) -> int:
        return self._client.num_samples

    @num_samples.setter
    def num_samples(self, value: int) -> None:
        self._client.num_samples = value

    def generate(
        self,
        prompts: Sequence[str],
        *,
        num_samples: int | None = None,
        sampling_kwargs: dict | None = None,
    ) -> list[QueryResult]:
        messages_list = [[{"role": "user", "content": prompt}] for prompt in prompts]
        return self._client.generate(
            messages_list,
            self._thinking,
            num_samples=num_samples,
            sampling_kwargs=sampling_kwargs,
        )


def create_client(
    model_name: str,
    *,
    num_samples: int,
    temperature: float | None,
    top_p: float | None,
    max_tokens: int,
    thinking: bool,
    timeout: float,
    seed: int,
    tensor_parallel_size: int,
    gpu_memory_utilization: float,
    max_preoutput_len: int = DEFAULT_MAX_PREOUTPUT_LEN,
    max_model_len: int = DEFAULT_MAX_MODEL_LEN,
    top_k: int | None = None,
    min_p: float | None = None,
    presence_penalty: float | None = None,
    repetition_penalty: float | None = None,
) -> GeminiClient | VLLMClient:
    """Create the client implied by model_name."""
    if model_name.startswith("gemini-"):
        return GeminiClient(
            model_name,
            num_samples=num_samples,
            temperature=1.0 if temperature is None else temperature,
            top_p=0.95 if top_p is None else top_p,
            max_tokens=max_tokens,
            thinking=thinking,
            timeout=timeout,
        )

    return VLLMClient(
        model_name,
        num_samples=num_samples,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        min_p=min_p,
        presence_penalty=presence_penalty,
        repetition_penalty=repetition_penalty,
        max_tokens=max_tokens,
        thinking=thinking,
        max_preoutput_len=max_preoutput_len,
        max_model_len=max_model_len,
        seed=seed,
        tensor_parallel_size=tensor_parallel_size,
        gpu_memory_utilization=gpu_memory_utilization,
    )
