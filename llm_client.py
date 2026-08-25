"""Pluggable script-LLM backends for transcript_gen.

Env:
  SCRIPT_LLM=anthropic|openai_compat   (default: anthropic)
  SCRIPT_MODEL=...                     (backend-specific model id)
  ANTHROPIC_API_KEY / ANTHROPIC_MODEL
  OPENAI_API_KEY or SCRIPT_LLM_API_KEY
  SCRIPT_LLM_BASE_URL                  (e.g. http://127.0.0.1:11434/v1 for Ollama)

Also used by `hf_tts_solver.py` to write TTS recipes, so a local Ollama model
can drive the whole pipeline with no cloud dependency.

Classes:
    LLMClient: Protocol every backend satisfies — a single `complete(system,
        user)` returning text. Structural, so a backend needs no base class.
    AnthropicClient: Claude via the official SDK. Needs ANTHROPIC_API_KEY.
    OpenAICompatClient: Anything speaking OpenAI Chat Completions — Ollama,
        vLLM, Groq, HF Inference. Auth is optional, since a local server
        usually wants none.

This module defines no global variables; configuration is read from the
environment at call time so a changed .env takes effect without a reimport.
"""
from __future__ import annotations

import os
from typing import Optional, Protocol


class LLMClient(Protocol):
    """One text completion from a system + user prompt pair."""

    def complete(self, system: str, user: str, *, model: Optional[str] = None) -> str: ...


def default_backend() -> str:
    """Backend named by SCRIPT_LLM, defaulting to anthropic."""
    return (os.getenv("SCRIPT_LLM") or "anthropic").strip().lower()


def default_model(backend: Optional[str] = None) -> str:
    """Model id for a backend: SCRIPT_MODEL wins, else that backend's default."""
    backend = (backend or default_backend()).lower()
    explicit = (os.getenv("SCRIPT_MODEL") or "").strip()
    if explicit:
        return explicit
    if backend in ("openai_compat", "openai", "gemma", "ollama"):
        return os.getenv("SCRIPT_LLM_MODEL", "gemma3:4b")
    # Reverted from Opus back to Sonnet: switching to Opus for transcript
    # generation, combined with needing fresh curriculum content for 15 new
    # languages across two machines simultaneously, exhausted the account's
    # configured API usage limit within hours. Sonnet is cheaper per token;
    # if the limit is a hard dollar cap rather than a per-model one, this may
    # not fully resolve it, but it's the cheapest thing to try first.
    return os.getenv("ANTHROPIC_MODEL", "claude-sonnet-5")


class AnthropicClient:
    """Claude through the official Anthropic SDK.

    Concatenates the text blocks of the response, dropping any non-text ones.
    """

    def complete(self, system: str, user: str, *, model: Optional[str] = None) -> str:
        api_key = os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            raise EnvironmentError(
                "ANTHROPIC_API_KEY not set. Create a key at "
                "https://console.anthropic.com/settings/keys and add it to .env"
            )
        from anthropic import Anthropic

        client = Anthropic(api_key=api_key)
        msg = client.messages.create(
            model=model or default_model("anthropic"),
            max_tokens=4096,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        return "".join(
            block.text for block in msg.content if getattr(block, "type", None) == "text"
        )


class OpenAICompatClient:
    """OpenAI Chat Completions API — works with Ollama, vLLM, Groq, HF Inference, etc."""

    def complete(self, system: str, user: str, *, model: Optional[str] = None) -> str:
        import requests

        api_key = (
            os.getenv("SCRIPT_LLM_API_KEY")
            or os.getenv("OPENAI_API_KEY")
            or os.getenv("HF_TOKEN")
            or ""
        ).strip()
        base = (
            os.getenv("SCRIPT_LLM_BASE_URL")
            or os.getenv("OPENAI_BASE_URL")
            or "http://127.0.0.1:11434/v1"
        ).rstrip("/")
        url = f"{base}/chat/completions"
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        payload = {
            "model": model or default_model("openai_compat"),
            "temperature": 0.7,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        # (connect, read). A single scalar applies the read budget to the
        # connect as well, so a `SCRIPT_LLM_BASE_URL` pointing at a host that
        # silently drops packets — a stale entry in `.env` is the usual way that
        # happens — costs three minutes per attempt and several per model, and
        # a whole resolve pass spends its afternoon timing out. Ten seconds is
        # far more than a reachable server needs to accept a socket, and the
        # read budget is untouched: a 30B model writing a recipe is slow.
        resp = requests.post(url, headers=headers, json=payload, timeout=(10, 180))
        if resp.status_code >= 400:
            raise RuntimeError(
                f"SCRIPT_LLM openai_compat error {resp.status_code}: {resp.text[:400]}"
            )
        data = resp.json()
        try:
            return data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError(f"unexpected SCRIPT_LLM response: {data!r}") from exc


def get_llm_client(backend: Optional[str] = None) -> LLMClient:
    name = (backend or default_backend()).strip().lower()
    if name in ("openai_compat", "openai", "gemma", "ollama"):
        return OpenAICompatClient()
    if name in ("anthropic", "haiku", "claude"):
        return AnthropicClient()
    raise ValueError(
        f"Unknown SCRIPT_LLM={name!r}. Use anthropic or openai_compat."
    )
