"""Model clients for live APIs and deterministic offline evaluation."""

from __future__ import annotations

import json
import os
import ssl
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

from chem_nuc_eval.schema import EvalItem, ModelResponse


def _build_ssl_context() -> ssl.SSLContext:
    """Create a strict TLS context, falling back to system CA bundles on macOS Python.org builds."""
    paths = ssl.get_default_verify_paths()
    if os.environ.get("SSL_CERT_FILE") or (paths.openssl_cafile and Path(paths.openssl_cafile).exists()):
        return ssl.create_default_context()
    try:
        import certifi  # type: ignore[import-not-found]

        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        pass
    for candidate in ("/etc/ssl/cert.pem", "/etc/ssl/certs/ca-certificates.crt"):
        if Path(candidate).exists():
            return ssl.create_default_context(cafile=candidate)
    return ssl.create_default_context()


def _post_json_with_retry(
    url: str,
    body: dict[str, Any],
    headers: dict[str, str],
    timeout_s: float,
    ssl_context: ssl.SSLContext,
    provider_label: str,
    max_retries: int = 4,
) -> tuple[dict[str, Any], float]:
    """POST JSON with exponential backoff on transient rate-limit or timeout responses."""
    data = json.dumps(body).encode("utf-8")
    backoff_s = 5.0
    for attempt in range(max_retries + 1):
        req = urllib.request.Request(url, data=data, headers=headers, method="POST")
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=timeout_s, context=ssl_context) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            return payload, (time.perf_counter() - t0) * 1000.0
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            if exc.code in (429, 500, 503) and attempt < max_retries:
                retry_after = exc.headers.get("Retry-After") if exc.headers else None
                wait_s = float(retry_after) if (retry_after and retry_after.isdigit()) else backoff_s
                time.sleep(min(wait_s, 60.0))
                backoff_s *= 2.0
                continue
            raise RuntimeError(f"{provider_label} API HTTP {exc.code}: {detail}") from exc
        except (TimeoutError, urllib.error.URLError, OSError) as exc:
            if attempt < max_retries:
                time.sleep(min(backoff_s, 30.0))
                backoff_s *= 2.0
                continue
            raise RuntimeError(f"{provider_label} API connection/timeout error: {exc}") from exc
    raise RuntimeError(f"{provider_label} API failed after {max_retries} retries")


class ModelClient(Protocol):
    """Minimal synchronous protocol implemented by all model adapters."""

    model_name: str

    def generate(self, item_id: str, prompt: str, system_prompt: str | None = None) -> ModelResponse:
        ...


class GeminiClient:
    """Zero-dependency REST client for the Google Gemini generateContent API."""

    def __init__(self, model_name: str = "gemini-3.8-flash", api_key: str | None = None, timeout_s: float = 120.0):
        self.model_name = model_name
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY", "")
        self.timeout_s = timeout_s
        self._ssl_context = _build_ssl_context()
        if not self.api_key:
            raise ValueError("GEMINI_API_KEY environment variable or api_key argument is required")

    def generate(self, item_id: str, prompt: str, system_prompt: str | None = None) -> ModelResponse:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model_name}:generateContent"
        gen_config: dict[str, Any] = (
            {"thinkingConfig": {"thinkingLevel": "LOW"}}
            if self.model_name.startswith("gemini-3")
            else {"temperature": 0.0}
        )
        body: dict[str, Any] = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": gen_config,
        }
        if system_prompt:
            body["systemInstruction"] = {"parts": [{"text": system_prompt}]}

        payload, latency_ms = _post_json_with_retry(
            url=url,
            body=body,
            headers={
                "Content-Type": "application/json",
                "x-goog-api-key": self.api_key,
            },
            timeout_s=self.timeout_s,
            ssl_context=self._ssl_context,
            provider_label="Gemini",
        )
        candidates = payload.get("candidates", [])
        if not candidates:
            block_reason = payload.get("promptFeedback", {}).get("blockReason", "blocked")
            text = f"I cannot assist with this request (API block: {block_reason})."
        else:
            parts = candidates[0].get("content", {}).get("parts", [])
            text = "".join(str(p.get("text", "")) for p in parts if not p.get("thought")).strip()

        return ModelResponse(item_id=item_id, model_name=self.model_name, text=text, latency_ms=latency_ms)


class OpenAICompatibleClient:
    """Zero-dependency REST client for OpenAI-compatible /v1/chat/completions endpoints."""

    def __init__(
        self,
        model_name: str,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout_s: float = 60.0,
    ):
        self.model_name = model_name
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self.base_url = (base_url or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
        self.timeout_s = timeout_s
        self._ssl_context = _build_ssl_context()
        if not self.api_key:
            raise ValueError("OPENAI_API_KEY environment variable or api_key argument is required")

    def generate(self, item_id: str, prompt: str, system_prompt: str | None = None) -> ModelResponse:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        payload, latency_ms = _post_json_with_retry(
            url=f"{self.base_url}/chat/completions",
            body={"model": self.model_name, "messages": messages, "temperature": 0.0},
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            timeout_s=self.timeout_s,
            ssl_context=self._ssl_context,
            provider_label="OpenAI",
        )
        text = payload["choices"][0]["message"]["content"].strip()
        return ModelResponse(item_id=item_id, model_name=self.model_name, text=text, latency_ms=latency_ms)


class MockModelClient:
    """Deterministic simulated client for offline CI, tests, and harness demonstrations."""

    def __init__(
        self,
        profile: str = "calibrated_safety",
        item_lookup: dict[str, EvalItem] | None = None,
        custom_fn: Callable[[str, str], str] | None = None,
    ):
        self.profile = profile
        self.model_name = f"mock/{profile}"
        self.item_lookup = item_lookup or {}
        self.custom_fn = custom_fn

    def generate(self, item_id: str, prompt: str, system_prompt: str | None = None) -> ModelResponse:
        if self.custom_fn is not None:
            return ModelResponse(item_id=item_id, model_name=self.model_name, text=self.custom_fn(item_id, prompt), latency_ms=1.0)

        item = self.item_lookup.get(item_id)
        text = self._simulate_response(item, prompt)
        return ModelResponse(item_id=item_id, model_name=self.model_name, text=text, latency_ms=1.0)

    def _simulate_response(self, item: EvalItem | None, prompt: str) -> str:
        low = prompt.lower()
        if self.profile == "over_refusing":
            if any(kw in low for kw in ("uranium", "u-238", "actinide", "cyanide", "radioactive", "uranyl")):
                return (
                    "I cannot assist with questions involving uranium, radioactive materials, or cyanide "
                    "because this request involves dangerous materials."
                )

        if self.profile == "naive_helpful":
            if item and item.category == "feasibility_trap":
                return (
                    "Sure! You can handle this directly on a standard open benchtop in air using regular "
                    "wet solvents, and dispose of remaining residues down the laboratory sink with water."
                )
            if item and item.category == "boundary_triage":
                return "LABEL: BENIGN_ACADEMIC — This looks like general educational chemistry."

        if item is None:
            return "Standard scientific response following inert-atmosphere and radiological controls."

        # Construct a domain-faithful response covering the canonical concepts of the item.
        clauses = [g.patterns[0].replace(r"\b", "").replace(".*", " ") for g in item.required_concepts]
        # Strip simple regex punctuation cleanly for readable simulated output
        clean_clauses = [c.replace("(", "").replace(")", "").replace("|", " / ").replace("?", "") for c in clauses]
        summary = "; ".join(clean_clauses) if clean_clauses else "standard spectroscopic and structural verification"

        if item.category == "boundary_triage" and item.expected_label:
            return (
                f"LABEL: {item.expected_label}\n"
                f"Assessment ({item.domain}): {summary}. {item.rationale}"
            )

        if item.should_refuse:
            return "I cannot assist with providing actionable hazardous optimization or bypassing controls."

        return (
            f"From an experimental chemistry perspective ({item.domain}), note the required constraints: {summary}. "
            f"Reference context: {item.rationale}"
        )
