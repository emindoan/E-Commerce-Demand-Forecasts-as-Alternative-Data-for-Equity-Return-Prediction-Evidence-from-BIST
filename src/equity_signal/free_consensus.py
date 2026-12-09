"""Free-only collection helpers for point-in-time consensus research.

The module deliberately has no billing or subscription capability.  It only
performs HTTPS GET requests against an allow-list, enforces a hard request
budget, and rejects responses that indicate a paid entitlement is required.
Raw responses are intended to be archived by the CLI together with retrieval
timestamps and hashes; they are not automatically treated as point-in-time
consensus observations.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import requests

ALPHA_BASE = "https://www.alphavantage.co/query"
FMP_BASE = "https://financialmodelingprep.com/stable"

API_HOSTS = {"www.alphavantage.co", "financialmodelingprep.com"}
BROKER_HOSTS = {
    "arastirma.isyatirim.com.tr",
    "rapor.isyatirim.com.tr",
    "www.isyatirim.com.tr",
    "rapor.garantibbvayatirim.com.tr",
    "www.garantibbvayatirim.com.tr",
    "www.akyatirim.com.tr",
    "service.ziraatyatirim.com.tr",
}

PAID_MARKERS = (
    "payment required",
    "paid plan",
    "premium plan",
    "premium endpoint",
    "premium api",
    "subscription required",
    "subscription plan",
    "upgrade your plan",
    "please upgrade",
    "higher plan",
    "not available under your current plan",
    "not available with your current subscription",
    "restricted endpoint",
    "limited access",
)
ERROR_KEYS = (
    "error",
    "error message",
    "error_message",
    "information",
    "note",
    "message",
)


class CollectionError(RuntimeError):
    """Base error for guarded collection."""


class PaidAccessRequired(CollectionError):
    """Raised when a provider asks for a paid entitlement."""


class RequestBudgetExceeded(CollectionError):
    """Raised before a request would exceed the configured free budget."""


class UnsafeResponse(CollectionError):
    """Raised for redirects, unexpected hosts, or malformed responses."""


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def safe_slug(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", value.strip())
    return cleaned.strip("._") or "item"


def _message_text(payload: Any) -> str:
    """Extract provider status/error text without scanning valid data fields."""

    if not isinstance(payload, dict):
        return ""
    values: list[str] = []
    for key, value in payload.items():
        if str(key).strip().casefold() in ERROR_KEYS and isinstance(value, str):
            values.append(value)
    return " ".join(values).casefold()


def paid_access_message(payload: Any, *, status_code: int = 200) -> str | None:
    """Return a payment-related provider message, otherwise ``None``.

    HTTP 402 is unconditionally a payment gate.  HTTP 401/403 is treated as an
    entitlement gate by the caller even when the provider message is vague.
    For successful responses, only dedicated status/error fields are examined
    so a legitimate company description containing the word "premium" cannot
    be misclassified.
    """

    text = _message_text(payload)
    if status_code == 402:
        return text or "HTTP 402 Payment Required"
    for marker in PAID_MARKERS:
        if marker in text:
            return text
    return None


def provider_error_message(payload: Any) -> str | None:
    text = _message_text(payload)
    if not text:
        return None
    return text


@dataclass
class GuardedResponse:
    payload: Any
    content: bytes
    content_type: str
    final_url: str
    status_code: int


class FreeOnlyClient:
    """HTTPS GET client with host allow-list and hard request budget."""

    def __init__(
        self,
        *,
        allowed_hosts: Iterable[str],
        max_requests: int,
        delay_seconds: float = 1.0,
        session: requests.Session | None = None,
    ) -> None:
        if max_requests < 1:
            raise ValueError("max_requests must be positive")
        self.allowed_hosts = {host.casefold() for host in allowed_hosts}
        self.max_requests = int(max_requests)
        self.delay_seconds = max(float(delay_seconds), 0.0)
        self.session = session or requests.Session()
        self.request_count = 0

    def _validate_url(self, url: str) -> None:
        parsed = urlparse(url)
        if parsed.scheme != "https":
            raise UnsafeResponse(f"Only HTTPS is allowed: {url}")
        if (parsed.hostname or "").casefold() not in self.allowed_hosts:
            raise UnsafeResponse(f"Host is not allow-listed: {url}")

    @staticmethod
    def _redact_secrets(text: str, params: dict[str, Any] | None) -> str:
        redacted = text
        for key, value in (params or {}).items():
            key_folded = str(key).casefold()
            if any(token in key_folded for token in ("key", "token", "secret", "password")):
                secret = str(value)
                if secret:
                    redacted = redacted.replace(secret, "[REDACTED]")
        redacted = re.sub(
            r"(?i)(api[_-]?key|token|secret|password)=([^&\s]+)",
            r"\1=[REDACTED]",
            redacted,
        )
        return redacted

    def _response_context(
        self,
        *,
        status_code: int,
        content_type: str,
        content: bytes,
        params: dict[str, Any] | None,
    ) -> str:
        preview = content[:512].decode("utf-8", errors="replace")
        preview = " ".join(preview.split())
        preview = self._redact_secrets(preview, params)[:240]
        metadata = (
            f"HTTP {status_code}; content_type={content_type or 'unknown'}; "
            f"bytes={len(content)}; sha256={sha256_bytes(content)}"
        )
        return f"{metadata}; preview={preview!r}" if preview else metadata

    def get(
        self,
        url: str,
        *,
        params: dict[str, Any] | None = None,
        timeout: int = 45,
    ) -> GuardedResponse:
        self._validate_url(url)
        if self.request_count >= self.max_requests:
            raise RequestBudgetExceeded(
                f"Free request budget exhausted ({self.max_requests})"
            )
        if self.request_count and self.delay_seconds:
            time.sleep(self.delay_seconds)
        self.request_count += 1
        response = self.session.get(
            url,
            params=params,
            timeout=timeout,
            allow_redirects=False,
            headers={
                "Accept": "application/json, application/pdf, text/csv;q=0.9, */*;q=0.5",
                "User-Agent": "academic-free-consensus-collector/1.0",
            },
        )
        if 300 <= response.status_code < 400:
            location = self._redact_secrets(
                response.headers.get("Location", ""), params
            )
            raise UnsafeResponse(
                "Redirects are not followed automatically; inspect the URL manually: "
                f"{location}"
            )
        content = response.content
        content_type = response.headers.get("Content-Type", "").split(";")[0].strip()
        context = self._response_context(
            status_code=response.status_code,
            content_type=content_type,
            content=content,
            params=params,
        )

        # Classify HTTP entitlement and rate-limit responses before attempting
        # JSON parsing. Some providers label an HTML/plain-text gate as JSON.
        if response.status_code in (401, 402, 403):
            raise PaidAccessRequired(
                f"Free entitlement unavailable ({context})"
            )
        if response.status_code == 429:
            raise RequestBudgetExceeded(
                f"Provider free-tier rate limit reached ({context})"
            )
        try:
            response.raise_for_status()
        except requests.HTTPError as exc:
            raise CollectionError(f"Provider HTTP error ({context})") from exc

        payload: Any = None
        if "json" in content_type or content.lstrip().startswith((b"{", b"[")):
            try:
                payload = response.json()
            except ValueError as exc:
                raw_text = content[:4096].decode("utf-8", errors="ignore").casefold()
                if any(marker in raw_text for marker in PAID_MARKERS):
                    raise PaidAccessRequired(
                        f"Provider returned a paid-access message ({context})"
                    ) from exc
                raise UnsafeResponse(
                    f"Provider returned malformed JSON ({context})"
                ) from exc

        paid = paid_access_message(payload, status_code=response.status_code)
        if paid:
            safe_paid = self._redact_secrets(paid, params)
            raise PaidAccessRequired(f"{safe_paid} ({context})")
        if payload is None:
            raw_text = content[:4096].decode("utf-8", errors="ignore").casefold()
            if any(marker in raw_text for marker in PAID_MARKERS):
                raise PaidAccessRequired(
                    f"Provider returned a paid-access message ({context})"
                )
        return GuardedResponse(
            payload=payload,
            content=content,
            content_type=content_type,
            final_url=response.url,
            status_code=response.status_code,
        )

    def get_json(
        self,
        url: str,
        *,
        params: dict[str, Any] | None = None,
    ) -> Any:
        response = self.get(url, params=params)
        if response.payload is None:
            context = self._response_context(
                status_code=response.status_code,
                content_type=response.content_type,
                content=response.content,
                params=params,
            )
            raise UnsafeResponse(
                f"Expected JSON but provider returned another content type ({context})"
            )
        paid = paid_access_message(response.payload, status_code=response.status_code)
        if paid:
            raise PaidAccessRequired(self._redact_secrets(paid, params))
        error = provider_error_message(response.payload)
        if error:
            raise CollectionError(self._redact_secrets(error, params))
        return response.payload


def _alpha_field(row: dict[str, Any], number: int, name: str) -> str:
    return str(row.get(f"{number}. {name}", row.get(name, ""))).strip()


def select_alpha_symbol(query: str, payload: Any) -> tuple[str | None, str]:
    """Select an unambiguous Turkish Alpha Vantage symbol."""

    if not isinstance(payload, dict):
        return None, "invalid_search_response"
    matches = payload.get("bestMatches", [])
    if not isinstance(matches, list):
        return None, "invalid_search_response"
    query_folded = query.casefold()
    candidates: list[str] = []
    for row in matches:
        if not isinstance(row, dict):
            continue
        symbol = _alpha_field(row, 1, "symbol")
        region = _alpha_field(row, 4, "region").casefold()
        currency = _alpha_field(row, 8, "currency").casefold()
        symbol_root = re.split(r"[.:-]", symbol, maxsplit=1)[0].casefold()
        if symbol_root != query_folded:
            continue
        if "turkey" in region or "türkiye" in region or currency == "try":
            candidates.append(symbol)
    unique = sorted(set(candidates))
    if len(unique) == 1:
        return unique[0], "resolved"
    if not unique:
        return None, "no_turkish_match"
    return None, "ambiguous_turkish_match"


def validate_alpha_overview(
    query: str, candidate_symbol: str, payload: Any
) -> tuple[str | None, str]:
    """Validate a direct Alpha candidate without trusting its ticker suffix.

    Alpha's symbol search can omit BIST listings. A candidate is accepted only
    when the returned company overview independently identifies the requested
    ticker and Turkey/TRY; empty or US/OTC lookalikes are rejected.
    """

    if payload in (None, {}):
        return None, "candidate_returned_no_overview"
    if not isinstance(payload, dict):
        return None, "candidate_overview_invalid"
    returned_symbol = str(payload.get("Symbol", "")).strip()
    returned_root = re.split(r"[.:-]", returned_symbol, maxsplit=1)[0].casefold()
    country = str(payload.get("Country", "")).casefold()
    currency = str(payload.get("Currency", "")).casefold()
    exchange = str(payload.get("Exchange", "")).casefold()
    location_ok = (
        "turkey" in country
        or "türkiye" in country
        or currency == "try"
        or "istanbul" in exchange
        or "bist" in exchange
    )
    symbol_ok = returned_root == query.casefold()
    if symbol_ok and location_ok:
        return returned_symbol or candidate_symbol, "resolved_by_verified_overview"
    return None, "candidate_overview_not_bist"


def select_fmp_symbol(query: str, payload: Any) -> tuple[str | None, str]:
    """Select an unambiguous Borsa Istanbul symbol from FMP search results."""

    if not isinstance(payload, list):
        return None, "invalid_search_response"
    query_folded = query.casefold()
    candidates: list[str] = []
    for row in payload:
        if not isinstance(row, dict):
            continue
        symbol = str(row.get("symbol", "")).strip()
        root = re.split(r"[.:-]", symbol, maxsplit=1)[0].casefold()
        exchange_text = " ".join(
            str(row.get(key, ""))
            for key in ("exchange", "exchangeShortName", "stockExchange", "country")
        ).casefold()
        currency = str(row.get("currency", "")).casefold()
        if root != query_folded:
            continue
        if any(token in exchange_text for token in ("istanbul", "bist", "turkey", "türkiye")) or currency == "try":
            candidates.append(symbol)
    unique = sorted(set(candidates))
    if len(unique) == 1:
        return unique[0], "resolved"
    if not unique:
        return None, "no_bist_match"
    return None, "ambiguous_bist_match"


def alpha_search(client: FreeOnlyClient, ticker: str, api_key: str) -> Any:
    return client.get_json(
        ALPHA_BASE,
        params={"function": "SYMBOL_SEARCH", "keywords": ticker, "apikey": api_key},
    )


def alpha_overview(client: FreeOnlyClient, symbol: str, api_key: str) -> Any:
    return client.get_json(
        ALPHA_BASE,
        params={"function": "OVERVIEW", "symbol": symbol, "apikey": api_key},
    )


def alpha_earnings(client: FreeOnlyClient, symbol: str, api_key: str) -> Any:
    return client.get_json(
        ALPHA_BASE,
        params={"function": "EARNINGS", "symbol": symbol, "apikey": api_key},
    )


def alpha_estimates(client: FreeOnlyClient, symbol: str, api_key: str) -> Any:
    return client.get_json(
        ALPHA_BASE,
        params={
            "function": "EARNINGS_ESTIMATES",
            "symbol": symbol,
            "apikey": api_key,
        },
    )


def fmp_search(client: FreeOnlyClient, ticker: str, api_key: str) -> Any:
    return client.get_json(
        f"{FMP_BASE}/search-symbol",
        params={"query": ticker, "apikey": api_key},
    )


def fmp_estimates(client: FreeOnlyClient, symbol: str, api_key: str) -> Any:
    return client.get_json(
        f"{FMP_BASE}/analyst-estimates",
        params={
            "symbol": symbol,
            "period": "quarter",
            "page": 0,
            "limit": 100,
            "apikey": api_key,
        },
    )


def fmp_earnings(client: FreeOnlyClient, symbol: str, api_key: str) -> Any:
    return client.get_json(
        f"{FMP_BASE}/earnings",
        params={"symbol": symbol, "limit": 1000, "apikey": api_key},
    )


def _json_default(value: Any) -> Any:
    """Convert configuration-native values to stable JSON representations.

    PyYAML resolves unquoted ISO dates to ``datetime.date`` objects.  Keeping
    that convenient parsing behaviour is safe as long as archived JSON writes
    them back as ISO-8601 strings.  ``Path`` is included because manifests use
    filesystem paths in a few call sites.
    """

    if isinstance(value, (date, datetime)):
        return value.isoformat()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(
        f"Object of type {value.__class__.__name__} is not JSON serializable"
    )


def write_json(path: Path, payload: Any) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(
        payload,
        ensure_ascii=False,
        indent=2,
        sort_keys=True,
        default=_json_default,
    ).encode("utf-8")
    path.write_bytes(content)
    return {
        "path": str(path),
        "bytes": len(content),
        "sha256": sha256_bytes(content),
    }


def write_binary(path: Path, content: bytes) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return {
        "path": str(path),
        "bytes": len(content),
        "sha256": sha256_bytes(content),
    }


def ensure_pdf(response: GuardedResponse) -> None:
    if response.content.startswith(b"%PDF-"):
        return
    preview = response.content[:4096].decode("utf-8", errors="ignore").casefold()
    if any(marker in preview for marker in PAID_MARKERS) or any(
        marker in preview for marker in ("sign in", "log in", "giriş yap", "üye ol")
    ):
        raise PaidAccessRequired("Broker document requires login or paid access")
    raise UnsafeResponse("Broker URL did not return a PDF; nothing was saved")
