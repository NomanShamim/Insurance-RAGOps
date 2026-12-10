"""Gemini client wrapper with per-attempt timeouts and bounded retries.

LLM_MODE=gemini     -> real Google Gemini calls (default)
LLM_MODE=simulated  -> fixed-latency fake responses for *infrastructure* load tests only.
                       Every response and metric is labelled mode="simulated".
"""
import asyncio
import logging
import random
import time
from dataclasses import dataclass

from google import genai
from google.genai import errors as genai_errors
from google.genai import types

from common.settings import env_float, env_int, env_str

log = logging.getLogger("generation")

RETRYABLE_CODES = {408, 429, 500, 502, 503, 504}


class LLMConfigError(Exception):
    """Missing / invalid configuration (e.g. no API key) - not retryable."""


class LLMUnavailableError(Exception):
    """LLM still failing after the bounded number of retries."""

    def __init__(self, message: str, attempts: int, last_code: int | None):
        super().__init__(message)
        self.attempts = attempts
        self.last_code = last_code


@dataclass
class LLMResult:
    text: str
    input_tokens: int
    output_tokens: int
    thinking_tokens: int
    attempts: int
    latency_s: float


class LLMClient:
    def __init__(self) -> None:
        self.mode = env_str("LLM_MODE", "gemini").lower()
        self.model = env_str("GEMINI_MODEL", "gemini-2.5-flash")
        self.timeout_s = env_float("LLM_TIMEOUT_S", 30)
        self.max_attempts = env_int("LLM_MAX_ATTEMPTS", 3)
        self.temperature = env_float("LLM_TEMPERATURE", 0.1)
        self.max_output_tokens = env_int("LLM_MAX_OUTPUT_TOKENS", 1024)
        self.thinking_budget = env_int("GEMINI_THINKING_BUDGET", 0)  # -1 = model default
        self.thinking_level = env_str("GEMINI_THINKING_LEVEL", "")   # for Gemini 3.x models
        self.sim_latency_s = env_float("SIM_LLM_LATENCY_S", 1.0)
        self.client = None
        if self.mode == "gemini":
            api_key = env_str("GEMINI_API_KEY")
            if not api_key or api_key.startswith("your-"):
                log.error("GEMINI_API_KEY is not configured; generation requests will fail")
                return
            http_options = types.HttpOptions(timeout=int(self.timeout_s * 1000))
            base_url = env_str("GEMINI_BASE_URL")  # only used for fault-injection tests
            if base_url:
                http_options = types.HttpOptions(timeout=int(self.timeout_s * 1000), base_url=base_url)
            self.client = genai.Client(api_key=api_key, http_options=http_options)
        elif self.mode != "simulated":
            raise ValueError(f"unknown LLM_MODE {self.mode!r}")

    @property
    def model_label(self) -> str:
        return "simulated" if self.mode == "simulated" else self.model

    def _config(self, system_instruction: str) -> types.GenerateContentConfig:
        kwargs = dict(system_instruction=system_instruction, temperature=self.temperature,
                      max_output_tokens=self.max_output_tokens)
        if self.thinking_level:      # Gemini 3.x: "minimal" | "low" | "medium" | "high"
            kwargs["thinking_config"] = types.ThinkingConfig(thinking_level=self.thinking_level)
        elif self.thinking_budget >= 0:  # Gemini 2.5: token budget (0 = off for Flash)
            kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=self.thinking_budget)
        return types.GenerateContentConfig(**kwargs)

    async def generate(self, system_instruction: str, prompt: str) -> LLMResult:
        if self.mode == "simulated":
            return await self._simulate(prompt)
        if self.client is None:
            raise LLMConfigError("GEMINI_API_KEY is missing - set it in .env")

        start = time.perf_counter()
        last_exc: Exception | None = None
        last_code: int | None = None
        for attempt in range(1, self.max_attempts + 1):
            try:
                resp = await self.client.aio.models.generate_content(
                    model=self.model, contents=prompt, config=self._config(system_instruction))
                usage = resp.usage_metadata
                return LLMResult(
                    text=(resp.text or "").strip(),
                    input_tokens=(usage.prompt_token_count or 0) if usage else 0,
                    output_tokens=(usage.candidates_token_count or 0) if usage else 0,
                    thinking_tokens=(getattr(usage, "thoughts_token_count", 0) or 0) if usage else 0,
                    attempts=attempt, latency_s=time.perf_counter() - start)
            except genai_errors.APIError as exc:
                last_exc, last_code = exc, exc.code
                if exc.code in (400, 401, 403, 404):
                    # Bad request / bad key / unknown model: retrying will not help.
                    raise LLMConfigError(f"Gemini rejected the request ({exc.code}): {exc.message}") from exc
                if exc.code not in RETRYABLE_CODES:
                    break
            except Exception as exc:  # timeouts, DNS/connection errors, ...
                last_exc, last_code = exc, None
            log.warning("gemini call failed", extra={
                "attempt": attempt, "max_attempts": self.max_attempts, "llm_error_code": last_code,
                "error": f"{type(last_exc).__name__}: {str(last_exc)[:200]}"})
            if attempt < self.max_attempts:
                await asyncio.sleep(min(8.0, 1.0 * 2 ** (attempt - 1)) + random.uniform(0, 0.5))
        raise LLMUnavailableError(
            f"Gemini unavailable after {self.max_attempts} attempts: {type(last_exc).__name__}",
            attempts=self.max_attempts, last_code=last_code)

    async def _simulate(self, prompt: str) -> LLMResult:
        start = time.perf_counter()
        await asyncio.sleep(max(0.0, random.gauss(self.sim_latency_s, self.sim_latency_s * 0.1)))
        return LLMResult(text="[SIMULATED LLM RESPONSE - infrastructure load test only] [1]",
                         input_tokens=len(prompt) // 4, output_tokens=20, thinking_tokens=0,
                         attempts=1, latency_s=time.perf_counter() - start)
