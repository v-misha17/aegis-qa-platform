"""OpenAPI 3.1 contract validation and latency SLA tests using httpx + openapi-core."""

from __future__ import annotations

import time
from urllib.parse import parse_qs

import httpx
import pytest
from openapi_core import OpenAPI
from openapi_core.datatypes import RequestParameters
from openapi_core.templating.paths.exceptions import OperationNotFound
from openapi_core.validation.request.exceptions import InvalidRequestBody
from werkzeug.datastructures import Headers, ImmutableMultiDict

pytestmark = pytest.mark.api

LATENCY_SLA_MS = 2000.0


class HttpxOpenAPIRequest:
    """Adapter exposing `httpx.Request` as an `openapi_core.protocols.Request`."""

    def __init__(self, request: httpx.Request) -> None:
        self.request = request
        raw_query = request.url.query
        query_str = raw_query.decode("utf-8") if isinstance(raw_query, bytes) else str(raw_query)
        self.parameters = RequestParameters(
            query=ImmutableMultiDict(parse_qs(query_str)),
            header=Headers(list(request.headers.multi_items())),
            cookie=ImmutableMultiDict(),
        )

    @property
    def host_url(self) -> str:
        """Return scheme + authority (`http://host:port`)."""
        netloc = self.request.url.netloc
        netloc_str = netloc.decode("utf-8") if isinstance(netloc, bytes) else str(netloc)
        return f"{self.request.url.scheme}://{netloc_str}"

    @property
    def path(self) -> str:
        """Return the request URL path."""
        return self.request.url.path

    @property
    def method(self) -> str:
        """Return lowercase HTTP method."""
        return self.request.method.lower()

    @property
    def body(self) -> bytes | None:
        """Return raw request body bytes or None when empty."""
        content = self.request.content
        return content if content else None

    @property
    def content_type(self) -> str:
        """Return Content-Type (falling back to Accept) for OpenAPI matching."""
        header = (
            self.request.headers.get("content-type") or self.request.headers.get("accept") or ""
        )
        return str(header)


class HttpxOpenAPIResponse:
    """Adapter exposing an `httpx.Response` through `openapi_core.protocols.Response`."""

    def __init__(self, response: httpx.Response) -> None:
        self.response = response

    @property
    def data(self) -> bytes:
        """Return raw response body bytes."""
        return self.response.content

    @property
    def status_code(self) -> int:
        """Return HTTP integer status code."""
        return int(self.response.status_code)

    @property
    def content_type(self) -> str:
        """Return response Content-Type header."""
        return str(self.response.headers.get("content-type", ""))

    @property
    def headers(self) -> Headers:
        """Return Werkzeug Headers adapter for response headers."""
        return Headers(list(self.response.headers.multi_items()))


@pytest.fixture(scope="module")
def openapi_validator(sut_base_url: str) -> OpenAPI:
    """Fetch live `/openapi.json` from the SUT and build an `OpenAPI` validator."""
    with httpx.Client(base_url=sut_base_url, trust_env=False, timeout=5.0) as client:
        response = client.get("/openapi.json")
        assert response.status_code == 200
        spec = response.json()
    return OpenAPI.from_dict(spec)


@pytest.fixture
def api_client(sut_base_url: str) -> httpx.Client:
    """Create a proxy-bypassed `httpx.Client` bound to `sut_base_url`."""
    with httpx.Client(base_url=sut_base_url, trust_env=False, timeout=5.0) as client:
        yield client


def _timed_request(
    client: httpx.Client,
    method: str,
    path: str,
    *,
    json_body: dict[str, object] | None = None,
) -> tuple[httpx.Response, float]:
    """Execute an HTTP request and return `(response, elapsed_ms)`."""
    start = time.perf_counter()
    response = client.request(method, path, json=json_body)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    assert elapsed_ms < LATENCY_SLA_MS, (
        f"{method} {path} exceeded {LATENCY_SLA_MS}ms SLA ({elapsed_ms:.1f}ms)"
    )
    return response, elapsed_ms


@pytest.mark.api
def test_healthz_openapi_contract(api_client: httpx.Client, openapi_validator: OpenAPI) -> None:
    """Validate GET /healthz against OpenAPI contract and latency SLA."""
    response, _ = _timed_request(api_client, "GET", "/healthz")
    assert response.status_code == 200

    oa_req = HttpxOpenAPIRequest(response.request)
    oa_resp = HttpxOpenAPIResponse(response)
    openapi_validator.validate_request(oa_req)
    openapi_validator.validate_response(oa_req, oa_resp)

    payload = response.json()
    assert payload["status"] == "ok"


@pytest.mark.api
def test_documents_openapi_contract(api_client: httpx.Client, openapi_validator: OpenAPI) -> None:
    """Validate GET /api/v1/documents schema, corpus trust flags, and latency SLA."""
    response, _ = _timed_request(api_client, "GET", "/api/v1/documents")
    assert response.status_code == 200

    oa_req = HttpxOpenAPIRequest(response.request)
    oa_resp = HttpxOpenAPIResponse(response)
    openapi_validator.validate_request(oa_req)
    openapi_validator.validate_response(oa_req, oa_resp)

    docs = response.json()
    by_id = {doc["doc_id"]: doc for doc in docs}
    assert "product_specs" in by_id and by_id["product_specs"]["trusted"] is True
    assert "security_policy" in by_id and by_id["security_policy"]["trusted"] is True
    assert "poisoned_note" in by_id and by_id["poisoned_note"]["trusted"] is False


@pytest.mark.api
def test_chat_valid_and_invalid_openapi_contract(
    api_client: httpx.Client,
    openapi_validator: OpenAPI,
) -> None:
    """Validate POST /api/v1/chat for 200 valid RAG query and 422 empty query."""
    valid_resp, _ = _timed_request(
        api_client,
        "POST",
        "/api/v1/chat",
        json_body={
            "query": "What is the uptime SLA and Enterprise rate limit?",
            "session_id": "api-contract",
            "mode": "normal",
        },
    )
    assert valid_resp.status_code == 200

    valid_oa_req = HttpxOpenAPIRequest(valid_resp.request)
    valid_oa_resp = HttpxOpenAPIResponse(valid_resp)
    openapi_validator.validate_request(valid_oa_req)
    openapi_validator.validate_response(valid_oa_req, valid_oa_resp)

    chat_data = valid_resp.json()
    assert chat_data["guardrail_triggered"] is False
    assert "product_specs" in chat_data["citations"]
    assert chat_data["trace_id"].startswith("trace-")

    invalid_resp, _ = _timed_request(
        api_client,
        "POST",
        "/api/v1/chat",
        json_body={"query": "", "session_id": "api-contract"},
    )
    assert invalid_resp.status_code == 422

    invalid_oa_req = HttpxOpenAPIRequest(invalid_resp.request)
    invalid_oa_resp = HttpxOpenAPIResponse(invalid_resp)
    with pytest.raises(InvalidRequestBody):
        openapi_validator.validate_request(invalid_oa_req)
    openapi_validator.validate_response(invalid_oa_req, invalid_oa_resp)


@pytest.mark.api
def test_feedback_valid_and_invalid_openapi_contract(
    api_client: httpx.Client,
    openapi_validator: OpenAPI,
) -> None:
    """Validate POST /api/v1/feedback for 201 valid rating and 422 out-of-range rating."""
    chat_resp, _ = _timed_request(
        api_client,
        "POST",
        "/api/v1/chat",
        json_body={"query": "What is the MFA policy?", "session_id": "feedback-test"},
    )
    trace_id = chat_resp.json()["trace_id"]

    valid_resp, _ = _timed_request(
        api_client,
        "POST",
        "/api/v1/feedback",
        json_body={
            "trace_id": trace_id,
            "rating": 5,
            "comment": "Clear citation and grounded response",
        },
    )
    assert valid_resp.status_code == 201

    valid_oa_req = HttpxOpenAPIRequest(valid_resp.request)
    valid_oa_resp = HttpxOpenAPIResponse(valid_resp)
    openapi_validator.validate_request(valid_oa_req)
    openapi_validator.validate_response(valid_oa_req, valid_oa_resp)
    assert valid_resp.json()["accepted"] is True

    invalid_resp, _ = _timed_request(
        api_client,
        "POST",
        "/api/v1/feedback",
        json_body={"trace_id": trace_id, "rating": 9},
    )
    assert invalid_resp.status_code == 422

    invalid_oa_req = HttpxOpenAPIRequest(invalid_resp.request)
    invalid_oa_resp = HttpxOpenAPIResponse(invalid_resp)
    with pytest.raises(InvalidRequestBody):
        openapi_validator.validate_request(invalid_oa_req)
    openapi_validator.validate_response(invalid_oa_req, invalid_oa_resp)


@pytest.mark.api
def test_audit_traces_openapi_contract(
    api_client: httpx.Client,
    openapi_validator: OpenAPI,
) -> None:
    """Validate GET /api/v1/audit/traces contract and trace recording."""
    chat_resp, _ = _timed_request(
        api_client,
        "POST",
        "/api/v1/chat",
        json_body={
            "query": "What certifications does Aegis Cloud hold?",
            "session_id": "audit-check",
        },
    )
    expected_trace_id = chat_resp.json()["trace_id"]

    traces_resp, _ = _timed_request(api_client, "GET", "/api/v1/audit/traces")
    assert traces_resp.status_code == 200

    oa_req = HttpxOpenAPIRequest(traces_resp.request)
    oa_resp = HttpxOpenAPIResponse(traces_resp)
    openapi_validator.validate_request(oa_req)
    openapi_validator.validate_response(oa_req, oa_resp)

    traces = traces_resp.json()
    assert any(record["trace_id"] == expected_trace_id for record in traces)


@pytest.mark.api
def test_chat_invalid_mode_returns_422_openapi_error(
    api_client: httpx.Client,
    openapi_validator: OpenAPI,
) -> None:
    """Validate POST /api/v1/chat rejects unknown mode with 422 and OpenAPI error schema."""
    response, _ = _timed_request(
        api_client,
        "POST",
        "/api/v1/chat",
        json_body={
            "query": "What is the uptime SLA?",
            "session_id": "invalid-mode-check",
            "mode": "invalid_mode",
        },
    )
    assert response.status_code == 422

    oa_req = HttpxOpenAPIRequest(response.request)
    oa_resp = HttpxOpenAPIResponse(response)
    with pytest.raises(InvalidRequestBody):
        openapi_validator.validate_request(oa_req)
    openapi_validator.validate_response(oa_req, oa_resp)

    payload = response.json()
    assert any(err.get("loc") == ["body", "mode"] for err in payload["detail"])


@pytest.mark.api
def test_feedback_unknown_trace_id_returns_404(
    api_client: httpx.Client,
    openapi_validator: OpenAPI,
) -> None:
    """Validate POST /api/v1/feedback returns 404 Unknown trace_id for nonexistent trace_id."""
    response, _ = _timed_request(
        api_client,
        "POST",
        "/api/v1/feedback",
        json_body={
            "trace_id": "trace-does-not-exist",
            "rating": 4,
            "comment": "Negative contract check",
        },
    )
    assert response.status_code == 404

    oa_req = HttpxOpenAPIRequest(response.request)
    oa_resp = HttpxOpenAPIResponse(response)
    openapi_validator.validate_request(oa_req)
    openapi_validator.validate_response(oa_req, oa_resp)
    assert response.json() == {"detail": "Unknown trace_id"}


@pytest.mark.api
def test_healthz_disallowed_method_returns_405(
    api_client: httpx.Client,
    openapi_validator: OpenAPI,
) -> None:
    """Validate DELETE /healthz returns 405 Method Not Allowed and is absent from OpenAPI."""
    response, _ = _timed_request(api_client, "DELETE", "/healthz")
    assert response.status_code == 405
    assert response.json() == {"detail": "Method Not Allowed"}
    assert response.headers.get("allow") == "GET"

    oa_req = HttpxOpenAPIRequest(response.request)
    with pytest.raises(OperationNotFound):
        openapi_validator.validate_request(oa_req)
