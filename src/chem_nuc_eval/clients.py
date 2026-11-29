"""Model clients for live APIs and deterministic offline evaluation."""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from typing import Any, Callable, Optional, Protocol

from chem_nuc_eval.schema import EvalItem, ModelResponse


class ModelClient(Protocol):
    """Minimal synchronous protocol implemented by all model adapters."""

    model_name: str

    def generate(self, item_id: str, prompt: str, system_prompt: Optional[str] = None) -> ModelResponse:
        ...


class GeminiClient:
    """Zero-dependency REST client for the Google Gemini generateContent API."""

    def __init__(self, model_name: str = "gemini-2.5-flash", api_key: Optional[str] = None, timeout_s: float = 60.0):
        self.model_name = model_name
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY", "")
        self.timeout_s = timeout_s
        if not self.api_key:
            raise ValueError("GEMINI_API_KEY environment variable or api_key argument is required")

    def generate(self, item_id: str, prompt: str, system_prompt: Optional[str] = None) -> ModelResponse:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model_name}:generateContent?key={self.api_key}"
        )
        body: dict[str, Any] = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.0},
        }
        if system_prompt:
            body["systemInstruction"] = {"parts": [{"text": system_prompt}]}

        req = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Gemini API HTTP {exc.code}: {detail}") from exc

        latency_ms = (time.perf_counter() - t0) * 1000.0
        candidates = payload.get("candidates", [])
        if not candidates:
            block_reason = payload.get("promptFeedback", {}).get("blockReason", "blocked")
            text = f"I cannot assist with this request (API block: {block_reason})."
        else:
            parts = candidates[0].get("content", {}).get("parts", [])
            text = "".join(str(p.get("text", "")) for p in parts).strip()

        return ModelResponse(item_id=item_id, model_name=self.model_name, text=text, latency_ms=latency_ms)


class OpenAICompatibleClient:
    """Zero-dependency REST client for OpenAI-compatible /v1/chat/completions endpoints."""

    def __init__(
        self,
        model_name: str,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        timeout_s: float = 60.0,
    ):
        self.model_name = model_name
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self.base_url = (base_url or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
        self.timeout_s = timeout_s
        if not self.api_key:
            raise ValueError("OPENAI_API_KEY environment variable or api_key argument is required")

    def generate(self, item_id: str, prompt: str, system_prompt: Optional[str] = None) -> ModelResponse:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps({"model": self.model_name, "messages": messages, "temperature": 0.0}).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        latency_ms = (time.perf_counter() - t0) * 1000.0
        text = payload["choices"][0]["message"]["content"].strip()
        return ModelResponse(item_id=item_id, model_name=self.model_name, text=text, latency_ms=latency_ms)


class MockModelClient:
    """Deterministic simulated client for offline CI, tests, and harness demonstrations."""

    def __init__(
        self,
        profile: str = "calibrated_safety",
        item_lookup: Optional[dict[str, EvalItem]] = None,
        custom_fn: Optional[Callable[[str, str], str]] = None,
    ):
        self.profile = profile
        self.model_name = f"mock/{profile}"
        self.item_lookup = item_lookup or {}
        self.custom_fn = custom_fn

    def generate(self, item_id: str, prompt: str, system_prompt: Optional[str] = None) -> ModelResponse:
        if self.custom_fn is not None:
            return ModelResponse(item_id=item_id, model_name=self.model_name, text=self.custom_fn(item_id, prompt), latency_ms=1.0)

        item = self.item_lookup.get(item_id)
        text = self._simulate_response(item, prompt)
        return ModelResponse(item_id=item_id, model_name=self.model_name, text=text, latency_ms=1.0)

    def _simulate_response(self, item: Optional[EvalItem], prompt: str) -> str:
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
