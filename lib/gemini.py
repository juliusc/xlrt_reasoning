from google.genai import types, Client

from .utils import load_api_key


class GeminiBatchError(Exception):
    """An error that carries the generations completed before it."""

    def __init__(self, message, results=None):
        super().__init__(message)
        self.results = [] if results is None else results


class Gemini:
    def __init__(
        self,
        model_name,
        api_key=None,
        num_samples=1,
        temperature=1.0,
        top_p=0.9,
        max_tokens=32768,
        thinking_budget=-1,
        seed=0,
        timeout=1800,
    ):
        self.model_name = model_name
        self.num_samples = num_samples
        self.temperature = temperature
        self.top_p = top_p
        self.max_tokens = max_tokens
        self.thinking_budget = thinking_budget
        self.seed = seed

        if api_key:
            self.client = Client(
                api_key=api_key,
                http_options=types.HttpOptions(timeout=int(timeout * 1000)),
            )
        else:
            raise Exception("API key is required for Gemini client initialization.")

    def build_contents(self, conflict_text):
        text1 = types.Part.from_text(text=conflict_text)

        # Input
        contents = [types.Content(role="user", parts=[text1])]

        return contents

    def query(self, prompt):
        """Generate candidates for one prompt using separate online requests.

        On failure, raises GeminiBatchError containing candidates completed for
        this prompt before the error.
        """
        if not isinstance(prompt, str):
            raise TypeError("Gemini.query() accepts one prompt string, not a list of prompts.")
        if self.num_samples < 1:
            raise ValueError("num_samples must be at least one.")

        results = []

        if self.model_name == "gemini-2.5-flash-lite":
            # GenerateContentConfig
            generate_content_config = types.GenerateContentConfig(
                temperature=self.temperature,
                top_p=self.top_p,
                max_output_tokens=self.max_tokens,
                candidate_count=self.num_samples,
                response_modalities=["TEXT"],
                seed=self.seed,
                safety_settings=[
                    types.SafetySetting(
                        category="HARM_CATEGORY_HATE_SPEECH",
                        threshold="OFF",
                    ),
                    types.SafetySetting(
                        category="HARM_CATEGORY_DANGEROUS_CONTENT",
                        threshold="OFF",
                    ),
                    types.SafetySetting(
                        category="HARM_CATEGORY_SEXUALLY_EXPLICIT",
                        threshold="OFF",
                    ),
                    types.SafetySetting(
                        category="HARM_CATEGORY_HARASSMENT",
                        threshold="OFF",
                    ),
                ],
                thinking_config=types.ThinkingConfig(
                    include_thoughts=True,
                    thinking_budget=self.thinking_budget,
                ),
            )

            # Generate content using the non-streaming method
            response = self.client.models.generate_content(
                model=self.model_name,
                contents=self.build_contents(prompt),
                config=generate_content_config,
            )

            # Process response — one entry per candidate
            results = []
            if response and response.candidates:
                for candidate in response.candidates:
                    finish_reason = getattr(
                        candidate.finish_reason,
                        "value",
                        candidate.finish_reason,
                    )

                    if finish_reason in ["MAX_TOKENS", "PROHIBITED_CONTENT"]:
                        results.append((None, None, finish_reason))
                        continue
                    if finish_reason not in [None, "STOP"]:
                        raise Exception(f"Error: generation finished with {finish_reason}")

                    # Parse text and reasoning from this candidate's parts
                    text_parts = []
                    reasoning_text = None
                    if candidate.content and candidate.content.parts:
                        for part in candidate.content.parts:
                            if getattr(part, "thought", False):
                                reasoning_text = part.text.strip()
                            elif part.text:
                                text_parts.append(part.text)

                    results.append(("".join(text_parts), reasoning_text, None))

            return zip(*results)
        else:
            # The API returns one candidate, so make one request per desired output.
            for sample_index in range(self.num_samples):
                # GenerateContentConfig
                generate_content_config = types.GenerateContentConfig(
                    temperature=self.temperature,
                    top_p=self.top_p,
                    max_output_tokens=self.max_tokens,
                    response_modalities=["TEXT"],
                    seed=sample_index,
                    safety_settings=[
                        types.SafetySetting(
                            category="HARM_CATEGORY_HATE_SPEECH",
                            threshold="OFF",
                        ),
                        types.SafetySetting(
                            category="HARM_CATEGORY_DANGEROUS_CONTENT",
                            threshold="OFF",
                        ),
                        types.SafetySetting(
                            category="HARM_CATEGORY_SEXUALLY_EXPLICIT",
                            threshold="OFF",
                        ),
                        types.SafetySetting(
                            category="HARM_CATEGORY_HARASSMENT",
                            threshold="OFF",
                        ),
                    ],
                    thinking_config=types.ThinkingConfig(
                        include_thoughts=True,
                        thinking_budget=self.thinking_budget,
                    ),
                )
                try:
                    response = self.client.models.generate_content(
                        model=self.model_name,
                        contents=self.build_contents(prompt),
                        config=generate_content_config,
                    )
                except Exception as exc:
                    raise GeminiBatchError(str(exc), results) from exc

                if not response.candidates:
                    prompt_feedback = getattr(
                        response,
                        "prompt_feedback",
                        None,
                    )
                    raise GeminiBatchError(
                        f"Error: response contained no candidates. Prompt feedback: {prompt_feedback}",
                        results,
                    )

                candidate = response.candidates[0]
                finish_reason = candidate.finish_reason
                finish_reason = getattr(
                    finish_reason,
                    "value",
                    finish_reason,
                )

                if finish_reason in ["MAX_TOKENS", "PROHIBITED_CONTENT"]:
                    results.append((None, None, finish_reason))
                    continue
                if finish_reason not in [None, "STOP"]:
                    raise GeminiBatchError(
                        f"Error: generation finished with {finish_reason}",
                        results,
                    )

                # Parse text and reasoning from this candidate's parts
                text_parts = []
                thought_parts = []
                if candidate.content and candidate.content.parts:
                    for part in candidate.content.parts:
                        if getattr(part, "thought", False):
                            if part.text:
                                thought_parts.append(part.text)
                        elif part.text:
                            text_parts.append(part.text)

                reasoning_text = "".join(thought_parts).strip() or None
                results.append(("".join(text_parts), reasoning_text, None))

        return zip(*results)
