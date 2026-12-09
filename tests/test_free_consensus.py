from __future__ import annotations

import json
from datetime import date, datetime, timezone

import pytest

from src.equity_signal.free_consensus import (
    BROKER_HOSTS,
    FreeOnlyClient,
    GuardedResponse,
    PaidAccessRequired,
    UnsafeResponse,
    ensure_pdf,
    paid_access_message,
    select_alpha_symbol,
    select_fmp_symbol,
    validate_alpha_overview,
    write_json,
)


class _FakeResponse:
    def __init__(
        self,
        *,
        status_code: int,
        content: bytes,
        content_type: str = "application/json",
    ) -> None:
        self.status_code = status_code
        self.content = content
        self.headers = {"Content-Type": content_type}
        self.url = "https://financialmodelingprep.com/stable/example"

    def json(self):
        return json.loads(self.content)

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise AssertionError("HTTP status should be classified before this call")


class _FakeSession:
    def __init__(self, response: _FakeResponse) -> None:
        self.response = response

    def get(self, *args, **kwargs):
        return self.response


def test_paid_access_message_detects_upgrade_gate() -> None:
    payload = {"Error Message": "Please upgrade your plan to access this endpoint"}
    assert paid_access_message(payload) is not None


def test_valid_data_field_does_not_trigger_paid_marker() -> None:
    payload = [{"company": "Premium Products AS", "estimatedEPS": 2.1}]
    assert paid_access_message(payload) is None


def test_alpha_symbol_requires_unique_turkish_match() -> None:
    payload = {
        "bestMatches": [
            {
                "1. symbol": "ULKER.IST",
                "2. name": "Ulker Biskuvi",
                "4. region": "Turkey",
                "8. currency": "TRY",
            },
            {
                "1. symbol": "ULKERX",
                "2. name": "Wrong company",
                "4. region": "United States",
                "8. currency": "USD",
            },
        ]
    }
    assert select_alpha_symbol("ULKER", payload) == ("ULKER.IST", "resolved")


def test_alpha_candidate_requires_independent_turkey_validation() -> None:
    accepted = {
        "Symbol": "ARCLK.IST",
        "Name": "Arcelik",
        "Country": "Turkey",
        "Currency": "TRY",
        "Exchange": "Istanbul",
    }
    rejected = {
        "Symbol": "ARCLK",
        "Name": "Unrelated US listing",
        "Country": "USA",
        "Currency": "USD",
        "Exchange": "NASDAQ",
    }

    assert validate_alpha_overview("ARCLK", "ARCLK.IST", accepted) == (
        "ARCLK.IST",
        "resolved_by_verified_overview",
    )
    assert validate_alpha_overview("ARCLK", "ARCLK.IST", rejected) == (
        None,
        "candidate_overview_not_bist",
    )


def test_fmp_symbol_requires_unique_bist_match() -> None:
    payload = [
        {
            "symbol": "ARCLK.IS",
            "name": "Arcelik AS",
            "exchangeShortName": "IST",
            "stockExchange": "Borsa Istanbul",
            "currency": "TRY",
        },
        {
            "symbol": "ARCLKX",
            "name": "Wrong company",
            "exchangeShortName": "OTC",
            "currency": "USD",
        },
    ]
    assert select_fmp_symbol("ARCLK", payload) == ("ARCLK.IS", "resolved")


def test_non_pdf_login_page_is_rejected_without_saving() -> None:
    response = GuardedResponse(
        payload=None,
        content=b"<html>Please log in to continue</html>",
        content_type="text/html",
        final_url="https://example.test/document",
        status_code=200,
    )
    with pytest.raises(PaidAccessRequired):
        ensure_pdf(response)


def test_real_pdf_signature_is_accepted() -> None:
    response = GuardedResponse(
        payload=None,
        content=b"%PDF-1.7\nmock",
        content_type="application/pdf",
        final_url="https://example.test/document.pdf",
        status_code=200,
    )
    ensure_pdf(response)


def test_verified_garanti_www_host_is_allowlisted() -> None:
    assert "www.garantibbvayatirim.com.tr" in BROKER_HOSTS


def test_http_entitlement_gate_is_classified_before_json_and_key_is_redacted() -> None:
    secret = "do-not-record-this-key"
    response = _FakeResponse(
        status_code=403,
        content=f"not-json apikey={secret}".encode(),
    )
    client = FreeOnlyClient(
        allowed_hosts={"financialmodelingprep.com"},
        max_requests=1,
        delay_seconds=0,
        session=_FakeSession(response),
    )

    with pytest.raises(PaidAccessRequired) as exc_info:
        client.get_json(
            "https://financialmodelingprep.com/stable/earnings",
            params={"symbol": "ARCLK.IS", "apikey": secret},
        )

    message = str(exc_info.value)
    assert "HTTP 403" in message
    assert "[REDACTED]" in message
    assert secret not in message


def test_malformed_json_includes_safe_diagnostics() -> None:
    secret = "another-secret-key"
    response = _FakeResponse(
        status_code=200,
        content=f'{{"broken": true, "apikey": "{secret}"'.encode(),
    )
    client = FreeOnlyClient(
        allowed_hosts={"financialmodelingprep.com"},
        max_requests=1,
        delay_seconds=0,
        session=_FakeSession(response),
    )

    with pytest.raises(UnsafeResponse) as exc_info:
        client.get_json(
            "https://financialmodelingprep.com/stable/earnings",
            params={"symbol": "ARCLK.IS", "apikey": secret},
        )

    message = str(exc_info.value)
    assert "malformed JSON" in message
    assert "sha256=" in message
    assert secret not in message


def test_write_json_serializes_yaml_dates_as_iso_8601(tmp_path) -> None:
    output = tmp_path / "manifest.json"

    write_json(
        output,
        {
            "published_at": date(2024, 7, 31),
            "retrieved_at": datetime(2026, 10, 14, 9, 30, tzinfo=timezone.utc),
            "output": tmp_path,
        },
    )

    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["published_at"] == "2024-07-31"
    assert payload["retrieved_at"] == "2026-10-14T09:30:00+00:00"
    assert payload["output"] == str(tmp_path)
