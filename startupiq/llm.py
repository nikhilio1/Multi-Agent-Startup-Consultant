"""Gemini client behind a tiny interface, so agents and the graph never import the SDK
and tests can inject a fake."""
import os
import time
from typing import Optional, Protocol, Type, TypeVar

from pydantic import BaseModel, ValidationError

T = TypeVar("T", bound=BaseModel)

DEFAULT_MODEL = "gemini-2.5-flash"   # override with GEMINI_MODEL; check Google's current model list


class LLMError(Exception):
    """Transport/provider failure with a message safe to show the user."""


class OutputParseError(LLMError):
    """The model answered, but the JSON did not match the schema (repairable)."""

    def __init__(self, details: str, raw: str):
        super().__init__(details)
        self.details, self.raw = details, raw


class LLM(Protocol):
    def generate_structured(self, system: str, user: str, schema: Type[T],
                            temperature: float = 0.2, max_output_tokens: int = 8192) -> T: ...


class GeminiLLM:
    def __init__(self, api_key: Optional[str] = None, model: Optional[str] = None,
                 max_retries: int = 3, timeout_s: float = 120.0):
        from google import genai
        from google.genai import errors, types
        key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not key:
            raise LLMError("No Gemini API key. Set GEMINI_API_KEY.")
        self._types, self._errors = types, errors
        self.model = model or os.environ.get("GEMINI_MODEL", DEFAULT_MODEL)
        self.max_retries = max_retries
        self.client = genai.Client(api_key=key, http_options=types.HttpOptions(timeout=int(timeout_s * 1000)))

    def generate_structured(self, system: str, user: str, schema: Type[T],
                            temperature: float = 0.2, max_output_tokens: int = 8192) -> T:
        types, errors = self._types, self._errors
        config = types.GenerateContentConfig(
            system_instruction=system, response_mime_type="application/json",
            response_schema=schema, temperature=temperature, max_output_tokens=max_output_tokens)
        resp = None
        for attempt in range(self.max_retries + 1):
            try:
                resp = self.client.models.generate_content(model=self.model, contents=user, config=config)
                break
            except errors.ClientError as e:
                code = getattr(e, "code", None)
                if code == 429 and attempt < self.max_retries:
                    time.sleep(2 ** attempt * 2)
                    continue
                if code in (401, 403):
                    raise LLMError("Gemini rejected the API key or the request is not permitted.") from None
                if code == 404:
                    raise LLMError(f"Gemini model '{self.model}' was not found. Set GEMINI_MODEL.") from None
                if code == 429:
                    raise LLMError("Gemini rate limit reached. Wait a minute and resume.") from None
                raise LLMError(f"Gemini rejected the request (HTTP {code}).") from None
            except errors.ServerError as e:
                if attempt < self.max_retries:
                    time.sleep(2 ** attempt * 2)
                    continue
                raise LLMError(f"Gemini is unavailable (HTTP {getattr(e, 'code', '5xx')}). Resume later.") from None
            except Exception as e:  # network, timeout
                if attempt < self.max_retries:
                    time.sleep(2 ** attempt * 2)
                    continue
                raise LLMError(f"Could not reach Gemini ({type(e).__name__}). Check the connection and resume.") from None
        text = getattr(resp, "text", None)
        if not text:
            reason = None
            try:
                reason = resp.candidates[0].finish_reason
            except Exception:
                pass
            raise LLMError(f"Gemini returned no content (finish reason: {reason}).")
        parsed = getattr(resp, "parsed", None)
        if isinstance(parsed, schema):
            return parsed
        try:
            return schema.model_validate_json(text)
        except ValidationError as e:
            raise OutputParseError(_short(e), text) from None


def _short(e: ValidationError, limit: int = 8) -> str:
    items = [f"{'.'.join(str(p) for p in err['loc'])}: {err['msg']}" for err in e.errors()[:limit]]
    more = len(e.errors()) - limit
    return "; ".join(items) + (f"; and {more} more" if more > 0 else "")


# ----------------------------------------------------------------------------
# Quota guard: stop before Google rejects the call, instead of burning retries
# ----------------------------------------------------------------------------
class QuotaExceeded(LLMError):
    """The configured daily or per-minute call limit was reached."""


class GuardedLLM:
    """Counts model calls. Waits (up to `max_wait_s`) when the per-minute window is full and
    raises QuotaExceeded when the daily limit is used up. A limit of 0 turns that limit off.
    Counters live in memory only; nothing about the API key is stored."""

    def __init__(self, inner: LLM, rpm: int = 10, rpd: int = 250, max_wait_s: float = 75.0,
                 clock=time.monotonic, sleep=time.sleep):
        self.inner, self.rpm, self.rpd, self.max_wait_s = inner, rpm, rpd, max_wait_s
        self._clock, self._sleep = clock, sleep
        self._recent: list = []
        self.used_today = 0

    @property
    def remaining_today(self) -> Optional[int]:
        return None if not self.rpd else max(0, self.rpd - self.used_today)

    def generate_structured(self, system: str, user: str, schema: Type[T],
                            temperature: float = 0.2, max_output_tokens: int = 8192) -> T:
        if self.rpd and self.used_today >= self.rpd:
            raise QuotaExceeded(f"The daily limit of {self.rpd} model calls is used up. "
                                "Resume tomorrow, raise the limit in the sidebar, or use another key.")
        if self.rpm:
            now = self._clock()
            self._recent = [t for t in self._recent if now - t < 60]
            if len(self._recent) >= self.rpm:
                wait = 60 - (now - self._recent[0]) + 0.5
                if wait > self.max_wait_s:
                    raise QuotaExceeded("The per-minute call limit was reached. Wait a minute, then resume.")
                self._sleep(wait)
                now = self._clock()
                self._recent = [t for t in self._recent if now - t < 60]
            self._recent.append(self._clock())
        self.used_today += 1
        return self.inner.generate_structured(system, user, schema, temperature, max_output_tokens)
