"""Thin wrappers around the AI model providers.

Default is Google Gemini (free tier available at aistudio.google.com).
Any OpenAI-compatible API also works, e.g. Groq (free tier) or OpenAI.
Every provider has complete(system, user) -> str and stream(system, user) -> pieces of text.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Protocol

# Tried in order: if Google renames or retires a model, the next one is used.
GEMINI_MODELS = ["gemini-3.6-flash", "gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemini-2.5-flash"]
GROQ_BASE_URL = "https://api.groq.com/openai/v1"


class LLM(Protocol):
    name: str

    def complete(self, system: str, user: str, json_mode: bool = False) -> str: ...

    # Optional: providers that can stream yield text pieces as they arrive.
    # def stream(self, system: str, user: str) -> Iterator[str]: ...


class LLMError(RuntimeError):
    """The AI provider could not be reached or refused the request."""


def _retryable(e) -> bool:
    """404 = model not available, 429 = that model's free quota is used up,
    5xx = model overloaded ("high demand"). These move on to the next model."""
    code = getattr(e, "code", None)
    return code in (404, 429) or (isinstance(code, int) and code >= 500)


@dataclass
class GeminiLLM:
    api_key: str
    models: list[str] = field(default_factory=lambda: list(GEMINI_MODELS))
    name: str = "Gemini"
    fast: bool = True  # turn the model's "thinking" down: much lower latency for SQL writing

    def __post_init__(self):
        from google import genai

        self._client = genai.Client(api_key=self.api_key)
        self._no_thinking_cfg: set[str] = set()  # models that rejected the thinking setting

    def _config(self, model: str, system: str, json_mode: bool):
        from google.genai import types

        kwargs = dict(system_instruction=system, temperature=0,
                      response_mime_type="application/json" if json_mode else "text/plain")
        if self.fast and model not in self._no_thinking_cfg:
            if model.startswith("gemini-2.5"):
                kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
            else:
                kwargs["thinking_config"] = types.ThinkingConfig(thinking_level=types.ThinkingLevel.LOW)
        return types.GenerateContentConfig(**kwargs)

    def _with_fallback(self, call):
        """Run call(model, config_builder) on each model until one works."""
        from google.genai import errors

        last_error = None
        for model in list(self.models):
            for _ in range(2):  # second pass only if the thinking setting was rejected
                try:
                    out = call(model)
                    self.name = f"Gemini ({model})"
                    self.models = [model] + [m for m in self.models if m != model]  # remember what worked
                    return out
                except errors.APIError as e:
                    if getattr(e, "code", None) == 400 and "think" in str(e).lower() \
                            and model not in self._no_thinking_cfg:
                        self._no_thinking_cfg.add(model)
                        continue
                    if _retryable(e):
                        last_error = e
                        break
                    raise LLMError(_friendly(e)) from e
        raise LLMError(_friendly(last_error) if last_error else "No Gemini model available")

    def complete(self, system: str, user: str, json_mode: bool = False) -> str:
        def call(model):
            resp = self._client.models.generate_content(
                model=model, contents=user, config=self._config(model, system, json_mode))
            return resp.text or ""

        return self._with_fallback(call)

    def stream(self, system: str, user: str):
        """Yield the answer piece by piece. The first piece is fetched inside the
        fallback loop, so a busy model still falls through to the next one."""
        def call(model):
            it = self._client.models.generate_content_stream(
                model=model, contents=user, config=self._config(model, system, False))
            first = next(it, None)
            return first, it

        first, it = self._with_fallback(call)
        if first is not None and first.text:
            yield first.text
        try:
            for chunk in it:
                if chunk.text:
                    yield chunk.text
        except Exception as e:  # connection dropped mid-answer
            raise LLMError(_friendly(e)) from e


@dataclass
class OpenAICompatibleLLM:
    api_key: str
    model: str
    base_url: str | None = None
    name: str = "OpenAI-compatible"

    def __post_init__(self):
        from openai import OpenAI

        self._client = OpenAI(api_key=self.api_key, base_url=self.base_url)
        self.name = f"{self.name} ({self.model})"

    def complete(self, system: str, user: str, json_mode: bool = False) -> str:
        import openai

        kwargs = {"response_format": {"type": "json_object"}} if json_mode else {}
        try:
            resp = self._client.chat.completions.create(
                model=self.model,
                temperature=0,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                **kwargs,
            )
        except openai.APIError as e:
            raise LLMError(_friendly(e)) from e
        return resp.choices[0].message.content or ""

    def stream(self, system: str, user: str):
        import openai

        try:
            resp = self._client.chat.completions.create(
                model=self.model, temperature=0, stream=True,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            )
            for chunk in resp:
                if chunk.choices and chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content
        except openai.APIError as e:
            raise LLMError(_friendly(e)) from e


def _friendly(e: Exception) -> str:
    text = str(e)
    if "503" in text or "UNAVAILABLE" in text or "high demand" in text:
        return "Google's free Gemini models are busy right now. Wait a minute and try again."
    if "429" in text or "RESOURCE_EXHAUSTED" in text or "rate" in text.lower():
        return "The free AI quota is used up for now. Wait a minute and try again."
    if "401" in text or "403" in text or "API key" in text or "PERMISSION_DENIED" in text:
        return "The API key was rejected. Check the key in your secrets."
    return f"AI provider error: {text[:300]}"


def from_settings(settings: dict) -> LLM:
    """Pick a provider from Streamlit secrets or environment variables."""
    def get(key):
        return settings.get(key) or os.environ.get(key)

    provider = (get("LLM_PROVIDER") or "gemini").lower()
    if provider == "gemini":
        key = get("GEMINI_API_KEY")
        if not key:
            raise LLMError("GEMINI_API_KEY is missing. Add it to .streamlit/secrets.toml.")
        models = [get("GEMINI_MODEL")] + GEMINI_MODELS if get("GEMINI_MODEL") else GEMINI_MODELS
        return GeminiLLM(api_key=key, models=list(dict.fromkeys(models)))
    if provider == "groq":
        key = get("GROQ_API_KEY")
        if not key:
            raise LLMError("GROQ_API_KEY is missing.")
        if not get("GROQ_MODEL"):
            raise LLMError("Set GROQ_MODEL to a model id from console.groq.com/docs/models.")
        return OpenAICompatibleLLM(api_key=key, model=get("GROQ_MODEL"), base_url=GROQ_BASE_URL, name="Groq")
    if provider == "openai":
        key = get("OPENAI_API_KEY")
        if not key:
            raise LLMError("OPENAI_API_KEY is missing.")
        if not get("OPENAI_MODEL"):
            raise LLMError("Set OPENAI_MODEL to a model id from platform.openai.com/docs/models.")
        return OpenAICompatibleLLM(api_key=key, model=get("OPENAI_MODEL"), name="OpenAI")
    raise LLMError(f"Unknown LLM_PROVIDER '{provider}'. Use gemini, groq or openai.")
