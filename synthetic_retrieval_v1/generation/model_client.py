"""Shared Gemma HTTP client, token-budget checks, and strict JSON parsing.

Used by all three query modes. This module has no generation command, performs
no requests on import, and never imports or executes repository snapshot code.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener


REQUIRED_GENERATION_SETTINGS = (
    "model_id", "api_base", "tokenizer_endpoint", "model_context_limit",
    "temperature", "max_output_tokens", "timeout_seconds",
    "max_retries", "concurrency", "chat_template_kwargs",
)


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def json_sha256(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()


def positive_integer(value: Any, name: str) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def endpoint(value: Any, name: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{name} must be an explicit HTTP(S) URL")
    parsed = urlsplit(value)
    if (
        parsed.scheme not in {"http", "https"} or not parsed.netloc
        or parsed.username is not None or parsed.password is not None
        or parsed.query or parsed.fragment
    ):
        raise ValueError(f"{name} must be an HTTP(S) URL without credentials, query, or fragment")
    return value.rstrip("/")


def execution_settings(config: dict[str, Any]) -> dict[str, Any]:
    generation = config.get("generation", {})
    if generation.get("configured") is not True:
        raise ValueError("Generation is not configured; agree settings and update pilot.yaml first")
    missing = [key for key in REQUIRED_GENERATION_SETTINGS if generation.get(key) is None]
    if missing:
        raise ValueError("Missing generation settings: " + ", ".join(missing))
    settings = {key: generation[key] for key in REQUIRED_GENERATION_SETTINGS}
    if not isinstance(settings["model_id"], str) or not settings["model_id"].strip():
        raise ValueError("model_id must be the explicitly selected served model name")
    settings["api_base"] = endpoint(settings["api_base"], "api_base")
    settings["tokenizer_endpoint"] = endpoint(settings["tokenizer_endpoint"], "tokenizer_endpoint")
    if urlsplit(settings["api_base"]).netloc != urlsplit(settings["tokenizer_endpoint"]).netloc:
        raise ValueError("Chat and tokenization must use the same configured server")
    for key in ("max_output_tokens", "model_context_limit"):
        positive_integer(settings[key], key)
    settings["input_token_budget"] = positive_integer(
        config["context"].get("input_token_budget"), "context.input_token_budget"
    )
    for key in ("temperature", "timeout_seconds"):
        value = settings[key]
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError(f"{key} must be a finite number")
    if not 0 <= settings["temperature"] <= 2 or settings["timeout_seconds"] <= 0:
        raise ValueError("Expected temperature in [0, 2] and a positive timeout")
    if type(settings["max_retries"]) is not int or settings["max_retries"] != 0:
        raise ValueError("This single-example runner requires max_retries: 0")
    if type(settings["concurrency"]) is not int or settings["concurrency"] != 1:
        raise ValueError("This single-example runner requires concurrency: 1")
    if not isinstance(settings["chat_template_kwargs"], dict):
        raise ValueError("chat_template_kwargs must be an explicitly chosen mapping, possibly empty")
    if settings["input_token_budget"] + settings["max_output_tokens"] > settings["model_context_limit"]:
        raise ValueError("Input budget plus output budget exceeds the configured context limit")
    settings["random_seed"] = generation.get("random_seed")
    if settings["random_seed"] is not None and type(settings["random_seed"]) is not int:
        raise ValueError("random_seed must be an integer or null")
    settings["api_key_env"] = generation.get("api_key_env")
    if settings["api_key_env"] is not None and not isinstance(settings["api_key_env"], str):
        raise ValueError("api_key_env must name an environment variable or be null")
    return settings


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def request_json(
    url: str, payload: dict[str, Any] | None, settings: dict[str, Any]
) -> dict[str, Any]:
    headers = {"Accept": "application/json"}
    key_env = settings["api_key_env"]
    if key_env:
        key = os.environ.get(key_env)
        if not key:
            raise ValueError(f"Configured API-key environment variable is unset: {key_env}")
        headers["Authorization"] = "Bearer " + key
    data = None
    if payload is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(payload, ensure_ascii=False).encode()
    request = Request(url, data=data, headers=headers, method="GET" if data is None else "POST")
    # Do not forward source packets through environment-configured proxies.
    opener = build_opener(ProxyHandler({}), NoRedirect())
    try:
        with opener.open(request, timeout=settings["timeout_seconds"]) as response:
            decoded = json.loads(response.read().decode())
    except HTTPError as error:
        # Do not print request headers, credentials, or echoed request bodies.
        raise ValueError(f"Server rejected {urlsplit(url).path} with HTTP {error.code}") from None
    except URLError as error:
        raise ValueError(f"Server connection failed: {error.reason}") from None
    if not isinstance(decoded, dict):
        raise ValueError("Server returned a JSON value other than an object")
    return decoded


def count_input_tokens(messages: list[dict[str, str]], settings: dict[str, Any]) -> dict[str, Any]:
    models = request_json(settings["api_base"] + "/models", None, settings)
    cards = models.get("data")
    if not isinstance(cards, list):
        raise ValueError("Model-list response has no data list")
    selected = [card for card in cards if isinstance(card, dict) and card.get("id") == settings["model_id"]]
    if len(selected) != 1:
        raise ValueError("The configured model is not uniquely present on the selected server")
    tokenized = request_json(settings["tokenizer_endpoint"], {
        "model": settings["model_id"],
        "messages": messages,
        "add_generation_prompt": True,
        "chat_template_kwargs": settings["chat_template_kwargs"],
    }, settings)
    count = positive_integer(tokenized.get("count"), "server tokenizer count")
    limits = [settings["model_context_limit"]]
    reported_limits = {
        "model_card": selected[0].get("max_model_len"),
        "tokenizer": tokenized.get("max_model_len"),
    }
    for limit in reported_limits.values():
        if type(limit) is int and limit > 0:
            limits.append(limit)
    effective_limit = min(limits)
    if count > settings["input_token_budget"]:
        raise ValueError(f"Input has {count} server-counted tokens, exceeding the configured input budget")
    if count + settings["max_output_tokens"] > effective_limit:
        raise ValueError("Server-counted input plus output allowance exceeds the model context limit")
    return {
        "input_tokens": count,
        "input_token_budget": settings["input_token_budget"],
        "output_token_budget": settings["max_output_tokens"],
        "configured_context_limit": settings["model_context_limit"],
        "server_reported_limits": reported_limits,
        "effective_context_limit": effective_limit,
        "method": "server_chat_tokenizer_with_submitted_messages_and_chat_template_kwargs",
        "character_count_fallback_used": False,
    }


def parse_generated_json(content: str) -> tuple[dict[str, Any], bool]:
    value = content.strip()
    fence = re.fullmatch(r"```(?:json)?\s*\n(.*?)\n```", value, flags=re.S | re.I)
    normalized_fence = fence is not None
    if fence:
        value = fence.group(1).strip()

    def unique_keys(pairs):
        result = {}
        for key, item in pairs:
            if key in result:
                raise ValueError(f"Generated JSON repeats the key: {key}")
            result[key] = item
        return result

    def invalid_constant(value):
        raise ValueError(f"Generated JSON contains a nonstandard constant: {value}")

    decoded = json.loads(value, object_pairs_hook=unique_keys, parse_constant=invalid_constant)
    if not isinstance(decoded, dict):
        raise ValueError("Generated JSON must contain one object")
    return decoded, normalized_fence
