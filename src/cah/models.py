"""Model profiles: the local vLLM endpoint, or the same / a frontier model through OpenRouter.

The OpenRouter profiles use mini-swe-agent's own OpenRouterModel (raw JSON in and out, so Anthropic reasoning
details go back to the API unchanged) with a longer request timeout, and pin the provider so a run never silently
switches serving stack. The key comes from OPENROUTER_API_KEY in the environment.
"""

from __future__ import annotations

import copy
import functools
import json
import os

OPENROUTER_API = "https://openrouter.ai/api/v1"

# name -> (model id on OpenRouter, request fields, USD per token for the Freehand meter line)
PROFILES: dict[str, dict] = {
    "or-qwen": {
        "model": "qwen/qwen3-coder-30b-a3b-instruct",
        # same sampling as the local runs; SiliconFlow serves the FP8 weights we used locally and does not take
        # repetition_penalty, so that one field is dropped
        "request": {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "max_tokens": 4096,
                    "provider": {"order": ["SiliconFlow"], "allow_fallbacks": False}},
        "pricing": {"input": 0.07e-6, "cached_input": 0.07e-6, "output": 0.28e-6},
        "reasoning_effort": None,
        "cache_control": None,
        "context_window": 262144,
    },
    "or-opus": {
        "model": "anthropic/claude-opus-5.5",
        # high reasoning effort, as in the Freehand paper; max_price keeps the request off the 2x-priced endpoint
        "request": {"max_tokens": 32000,
                    "provider": {"order": ["Anthropic"], "allow_fallbacks": True,
                                 "max_price": {"prompt": 4, "completion": 20}}},
        "pricing": {"input": 4e-6, "cached_input": 0.2e-6, "cache_write": 5e-6, "output": 20e-6},
        "reasoning_effort": "high",
        "cache_control": "default_end",
        "context_window": 1000000,
    },
}


@functools.cache
def _openrouter_class():
    """Defined lazily so that importing this module does not pull in mini-swe-agent's model stack."""
    import requests

    from minisweagent.models.openrouter_model import (
        OpenRouterAPIError,
        OpenRouterAuthenticationError,
        OpenRouterModel,
        OpenRouterRateLimitError,
    )
    from minisweagent.models.utils.actions_toolcall import BASH_TOOL

    class CahOpenRouterModel(OpenRouterModel):
        """Upstream OpenRouterModel with a configurable timeout (a high-effort reasoning call can exceed its fixed 60 s)."""

        def __init__(self, *, request_timeout: int = 600, **kwargs):
            super().__init__(**kwargs)
            self._timeout = request_timeout

        def _query(self, messages: list[dict[str, str]], **kwargs):
            headers = {"Authorization": f"Bearer {self._api_key}", "Content-Type": "application/json"}
            payload = {"model": self.config.model_name, "messages": messages, "tools": [BASH_TOOL],
                       "usage": {"include": True}, **(self.config.model_kwargs | kwargs)}
            try:
                response = requests.post(f"{OPENROUTER_API}/chat/completions", headers=headers, data=json.dumps(payload),
                                         timeout=self._timeout)
                response.raise_for_status()
                data = response.json()
            except requests.exceptions.HTTPError as e:
                if response.status_code == 401:
                    raise OpenRouterAuthenticationError("OpenRouter authentication failed") from e
                if response.status_code == 429:
                    raise OpenRouterRateLimitError("Rate limit exceeded") from e
                raise OpenRouterAPIError(f"HTTP {response.status_code}: {response.text[:2000]}") from e
            except requests.exceptions.RequestException as e:
                raise OpenRouterAPIError(f"Request failed: {e}") from e
            if "error" in data and not data.get("choices"):  # OpenRouter reports some upstream failures with HTTP 200
                raise OpenRouterAPIError(f"upstream error: {json.dumps(data['error'])[:2000]}")
            return data

    return CahOpenRouterModel


def model_config(cfg: dict, profile: str) -> dict:
    """The `model:` section of agent.yaml rewritten for a profile ("local" keeps it as is)."""
    if profile == "local":
        return cfg["model"]
    p = PROFILES[profile]
    m = copy.deepcopy(cfg["model"])
    m["model_name"] = p["model"]
    kwargs = dict(p["request"])
    if p["reasoning_effort"]:
        kwargs["reasoning"] = {"effort": p["reasoning_effort"]}
    m["model_kwargs"] = kwargs
    m["set_cache_control"] = p["cache_control"]
    m.pop("litellm_model_registry", None)
    return m


def make_model(cfg: dict, profile: str):
    if profile == "local":
        from minisweagent.models.litellm_model import LitellmModel

        return LitellmModel(**cfg["model"])
    return _openrouter_class()(**model_config(cfg, profile))


def key_usage() -> float | None:
    """USD spent so far on the OpenRouter key (for a ground-truth cost per run); None if unavailable."""
    import requests

    try:
        r = requests.get(f"{OPENROUTER_API}/key", headers={"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}"},
                         timeout=30)
        return float(r.json()["data"]["usage"])
    except Exception:  # noqa: BLE001
        return None
