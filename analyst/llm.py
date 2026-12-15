"""Thin wrappers around the AI model providers.

Default is Google Gemini (free tier available at aistudio.google.com).
Any OpenAI-compatible API also works, e.g. Groq (free tier) or OpenAI.
Every provider exposes one method: complete(system, user) -> str.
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


class LLMError(RuntimeError):
    """The AI provider could not be reached or refused the request."""


@dataclass
class GeminiLLM:
    api_key: str
    models: list[str] = field(default_factory=lambda: list(GEMINI_MODELS))
    name: str = "Gemini"

    def __post_init__(self):
        from google import genai

        self._client = genai.Client(api_key=self.api_key)

    def complete(self, system: str, user: str, json_mode: bool = False) -> str:
        from google.genai import errors, types

        config = types.GenerateContentConfig(
            system_instruction=system,
            temperature=0,
            response_mime_type="application/json" if json_mode else "text/plain",
        )
        last_error = None
        for model in self.models:
            try:
                resp = self._client.models.generate_content(model=model, contents=user, config=config)
                self.name = f"Gemini ({model})"
                self.models = [model] + [m for m in self.models if m != model]  # remember what worked
                return resp.text or ""
            except errors.APIError as e:
                # 404 = model not available, 429 = this model's free quota is used up,
                # 5xx = model overloaded ("high demand"): try the next model in the list.
                # Anything else (e.g. a bad API key) is a real error.
                code = getattr(e, "code", None)
                if code in (404, 429) or (isinstance(code, int) and code >= 500):
                    last_error = e
                    continue
                raise LLMError(_friendly(e)) from e
        raise LLMError(_friendly(last_error) if last_error else "No Gemini model available")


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
