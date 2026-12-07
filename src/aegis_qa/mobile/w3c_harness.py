"""Lightweight local W3C WebDriver + Appium HTTP harness for deterministic CI testing."""

from __future__ import annotations

import json
import re
import threading
import uuid
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import unquote, urlparse

W3C_ELEMENT_KEY = "element-6066-11e4-a52e-4f735466cecf"

# Valid 1x1 transparent PNG encoded as base64.
_PNG_1X1_BASE64 = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk"
    "+A8AAQUBAScY42YAAAAASUVORK5CYII="
)

_IOS_PREDICATE_NAME_RE = re.compile(r"""name\s*==\s*['"]([^'"]+)['"]""")
_IOS_PREDICATE_TYPE_RE = re.compile(r"""type\s*==\s*['"]([^'"]+)['"]""")
_CSS_ID_RE = re.compile(r"""^\[id=['"]([^'"]+)['"]\]$""")
_XPATH_ATTR_RE = re.compile(r"""@(?:name|content-desc|resource-id|id)=['"]([^'"]+)['"]""")


@dataclass(frozen=True)
class W3CCommandRecord:
    """Single HTTP W3C WebDriver command observed by `W3CAppiumHarness`."""

    method: str
    path: str
    body: dict[str, Any] | None
    status_code: int


@dataclass
class _VirtualElement:
    """In-memory mobile UI element exposed over W3C WebDriver routes."""

    element_id: str
    accessibility_id: str
    element_type: str
    resource_id: str
    text: str = ""
    displayed: bool = True
    enabled: bool = True
    attributes: dict[str, str] = field(default_factory=dict)

    def to_w3c_ref(self) -> dict[str, str]:
        return {W3C_ELEMENT_KEY: self.element_id}

    def get_attribute(self, name: str) -> str | None:
        if name == "text":
            return self.text
        if name in {"name", "content-desc", "accessibility-id"}:
            return self.accessibility_id
        if name in {"resource-id", "id"}:
            return self.resource_id
        if name == "type":
            return self.element_type
        return self.attributes.get(name)


@dataclass
class _VirtualSession:
    """Stateful virtual mobile app session (`login` -> `assistant` screen)."""

    session_id: str
    capabilities: dict[str, Any]
    current_screen: str = "login"
    timeouts: dict[str, int] = field(
        default_factory=lambda: {"implicit": 0, "pageLoad": 300000, "script": 30000}
    )
    elements: dict[str, dict[str, _VirtualElement]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.elements:
            self.elements = {
                "login": {
                    "login_username_input": _VirtualElement(
                        element_id="el-login-user",
                        accessibility_id="login_username_input",
                        element_type="XCUIElementTypeTextField",
                        resource_id="com.aegis.assistant:id/username_input",
                    ),
                    "login_password_input": _VirtualElement(
                        element_id="el-login-pass",
                        accessibility_id="login_password_input",
                        element_type="XCUIElementTypeSecureTextField",
                        resource_id="com.aegis.assistant:id/password_input",
                    ),
                    "login_submit_button": _VirtualElement(
                        element_id="el-login-submit",
                        accessibility_id="login_submit_button",
                        element_type="XCUIElementTypeButton",
                        resource_id="com.aegis.assistant:id/login_button",
                        text="Sign In",
                    ),
                    "login_error_banner": _VirtualElement(
                        element_id="el-login-error",
                        accessibility_id="login_error_banner",
                        element_type="XCUIElementTypeStaticText",
                        resource_id="com.aegis.assistant:id/error_banner",
                        text="",
                        displayed=False,
                    ),
                },
                "assistant": {
                    "assistant_welcome_banner": _VirtualElement(
                        element_id="el-assistant-welcome",
                        accessibility_id="assistant_welcome_banner",
                        element_type="XCUIElementTypeStaticText",
                        resource_id="com.aegis.assistant:id/welcome_banner",
                        text="Welcome",
                    ),
                    "assistant_query_input": _VirtualElement(
                        element_id="el-assistant-query",
                        accessibility_id="assistant_query_input",
                        element_type="XCUIElementTypeTextField",
                        resource_id="com.aegis.assistant:id/query_input",
                    ),
                    "assistant_send_button": _VirtualElement(
                        element_id="el-assistant-send",
                        accessibility_id="assistant_send_button",
                        element_type="XCUIElementTypeButton",
                        resource_id="com.aegis.assistant:id/send_button",
                        text="Ask",
                    ),
                    "assistant_answer_text": _VirtualElement(
                        element_id="el-assistant-answer",
                        accessibility_id="assistant_answer_text",
                        element_type="XCUIElementTypeStaticText",
                        resource_id="com.aegis.assistant:id/answer_text",
                        text="",
                    ),
                    "assistant_citations_label": _VirtualElement(
                        element_id="el-assistant-citations",
                        accessibility_id="assistant_citations_label",
                        element_type="XCUIElementTypeStaticText",
                        resource_id="com.aegis.assistant:id/citations_label",
                        text="",
                    ),
                },
            }

    def _active_elements(self) -> dict[str, _VirtualElement]:
        return self.elements[self.current_screen]

    def get_element_by_id(self, element_id: str) -> _VirtualElement | None:
        for screen_elems in self.elements.values():
            for elem in screen_elems.values():
                if elem.element_id == element_id:
                    return elem
        return None

    def find_elements(self, using: str, value: str) -> list[_VirtualElement]:
        active = list(self._active_elements().values())
        if using == "accessibility id":
            return [el for el in active if el.accessibility_id == value]

        if using == "-ios predicate string":
            name_match = _IOS_PREDICATE_NAME_RE.search(value)
            type_match = _IOS_PREDICATE_TYPE_RE.search(value)
            if not name_match:
                return []
            target_name = name_match.group(1)
            target_type = type_match.group(1) if type_match else None
            return [
                el
                for el in active
                if el.accessibility_id == target_name
                and (target_type is None or el.element_type == target_type)
            ]

        if using == "id":
            return [el for el in active if el.resource_id == value or el.accessibility_id == value]

        if using == "css selector":
            css_match = _CSS_ID_RE.match(value.strip())
            if css_match:
                target_id = css_match.group(1)
                return [
                    el
                    for el in active
                    if el.resource_id == target_id or el.accessibility_id == target_id
                ]
            return []

        if using == "xpath":
            attr_match = _XPATH_ATTR_RE.search(value)
            if attr_match:
                target = attr_match.group(1)
                return [
                    el
                    for el in active
                    if el.accessibility_id == target or el.resource_id == target
                ]
            return []

        return []

    def click_element(self, elem: _VirtualElement) -> None:
        if elem.accessibility_id == "login_submit_button":
            login_elems = self.elements["login"]
            username = login_elems["login_username_input"].text.strip()
            password = login_elems["login_password_input"].text.strip()
            error_banner = login_elems["login_error_banner"]
            if username and password and password.lower() not in {"invalid", "wrong", "bad"}:
                error_banner.text = ""
                error_banner.displayed = False
                self.current_screen = "assistant"
                self.elements["assistant"]["assistant_welcome_banner"].text = (
                    f"Welcome, {username}"
                )
            else:
                error_banner.text = "Invalid username or password."
                error_banner.displayed = True
            return

        if elem.accessibility_id == "assistant_send_button":
            assistant_elems = self.elements["assistant"]
            query = assistant_elems["assistant_query_input"].text.strip()
            lowered = query.lower()
            if any(tok in lowered for tok in ("mfa", "security", "password", "auth")):
                answer = (
                    "Aegis Security Policy requires hardware-backed MFA and "
                    "TLS 1.3 for all production API access."
                )
                citations = "[1] security_policy.md"
            elif any(tok in lowered for tok in ("aegis", "rag", "spec", "architecture")):
                answer = (
                    "Aegis QA Platform runs deterministic offline RAG retrieval "
                    "with groundedness and citation verification."
                )
                citations = "[1] product_specs.md"
            else:
                answer = f"Grounded Aegis response for: {query or 'empty query'}."
                citations = "[1] security_policy.md, [2] product_specs.md"
            assistant_elems["assistant_answer_text"].text = answer
            assistant_elems["assistant_citations_label"].text = citations


class _HarnessHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, server_address: tuple[str, int], harness: W3CAppiumHarness) -> None:
        self.harness = harness
        super().__init__(server_address, _W3CRequestHandler)


class _W3CRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _read_json_body(self) -> dict[str, Any] | None:
        raw_len = self.headers.get("Content-Length")
        if not raw_len:
            return None
        length = int(raw_len)
        if length <= 0:
            return None
        payload = self.rfile.read(length)
        decoded = json.loads(payload.decode("utf-8"))
        if isinstance(decoded, dict):
            return decoded
        return {"raw": decoded}

    def _send_w3c(self, status: HTTPStatus, payload: dict[str, Any]) -> None:
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(status.value)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(raw)

    def _dispatch(self, method: str) -> None:
        parsed_path = urlparse(self.path).path
        body = self._read_json_body() if method in {"POST", "PUT", "PATCH"} else None
        status, response_payload = self.server.harness._handle_command(  # type: ignore[attr-defined]
            method=method,
            path=parsed_path,
            body=body,
        )
        self._send_w3c(status, response_payload)

    def do_GET(self) -> None:
        self._dispatch("GET")

    def do_POST(self) -> None:
        self._dispatch("POST")

    def do_DELETE(self) -> None:
        self._dispatch("DELETE")


class W3CAppiumHarness:
    """Threaded in-process W3C WebDriver + Appium server for CI mobile tests."""

    def __init__(self, host: str = "127.0.0.1", port: int = 0) -> None:
        self._host = host
        self._port = port
        self._server: _HarnessHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self._lock = threading.RLock()
        self._sessions: dict[str, _VirtualSession] = {}
        self.command_log: list[W3CCommandRecord] = []

    @property
    def base_url(self) -> str:
        """Return the active HTTP base URL (e.g. `http://127.0.0.1:<port>`)."""
        if self._server is None:
            raise RuntimeError("W3CAppiumHarness has not been started.")
        host, port = self._server.server_address[:2]
        return f"http://{host}:{port}"

    def start(self) -> W3CAppiumHarness:
        """Start the threaded W3C HTTP server on an ephemeral port."""
        if self._server is not None:
            return self
        self._server = _HarnessHTTPServer((self._host, self._port), self)
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            name="aegis-w3c-appium-harness",
            daemon=True,
        )
        self._thread.start()
        return self

    def stop(self) -> None:
        """Shutdown and close the W3C HTTP server."""
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def __enter__(self) -> W3CAppiumHarness:
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()

    @staticmethod
    def _w3c_error(error: str, message: str) -> dict[str, Any]:
        return {"value": {"error": error, "message": message, "stacktrace": ""}}

    def _merge_capabilities(self, body: dict[str, Any] | None) -> dict[str, Any] | None:
        if not body or not isinstance(body.get("capabilities"), dict):
            return None
        caps_obj = body["capabilities"]
        always = caps_obj.get("alwaysMatch") or {}
        first_list = caps_obj.get("firstMatch") or [{}]
        first = first_list[0] if first_list else {}
        if not isinstance(always, dict) or not isinstance(first, dict):
            return None
        merged = {**always, **first}
        if "platformName" not in merged:
            return None
        return merged

    def _handle_command(
        self,
        method: str,
        path: str,
        body: dict[str, Any] | None,
    ) -> tuple[HTTPStatus, dict[str, Any]]:
        with self._lock:
            status, payload = self._route(method, path, body)
            self.command_log.append(
                W3CCommandRecord(
                    method=method,
                    path=path,
                    body=body,
                    status_code=status.value,
                )
            )
            return status, payload

    def _route(
        self,
        method: str,
        path: str,
        body: dict[str, Any] | None,
    ) -> tuple[HTTPStatus, dict[str, Any]]:
        if method == "GET" and path == "/status":
            return HTTPStatus.OK, {
                "value": {"ready": True, "message": "Aegis W3C Appium Harness ready"}
            }

        if method == "POST" and path == "/session":
            merged_caps = self._merge_capabilities(body)
            if merged_caps is None:
                return HTTPStatus.BAD_REQUEST, self._w3c_error(
                    "invalid argument",
                    "Missing W3C capabilities.alwaysMatch/firstMatch with platformName.",
                )
            sid = uuid.uuid4().hex
            self._sessions[sid] = _VirtualSession(session_id=sid, capabilities=merged_caps)
            return HTTPStatus.OK, {
                "value": {"sessionId": sid, "capabilities": merged_caps}
            }

        parts = [unquote(part) for part in path.strip("/").split("/") if part]
        if len(parts) < 2 or parts[0] != "session":
            return HTTPStatus.NOT_FOUND, self._w3c_error(
                "unknown command", f"Unsupported route: {method} {path}"
            )

        sid = parts[1]
        session = self._sessions.get(sid)
        if session is None:
            return HTTPStatus.NOT_FOUND, self._w3c_error(
                "invalid session id", f"Session {sid!r} does not exist."
            )

        tail = parts[2:]
        if method == "DELETE" and not tail:
            del self._sessions[sid]
            return HTTPStatus.OK, {"value": None}

        if tail == ["timeouts"]:
            if method == "GET":
                return HTTPStatus.OK, {"value": dict(session.timeouts)}
            if method == "POST" and body:
                for key in ("implicit", "pageLoad", "script"):
                    if key in body and isinstance(body[key], (int, float)):
                        session.timeouts[key] = int(body[key])
                return HTTPStatus.OK, {"value": None}

        if method == "POST" and tail in (["element"], ["elements"]):
            using = str((body or {}).get("using", ""))
            value = str((body or {}).get("value", ""))
            matches = session.find_elements(using=using, value=value)
            if tail == ["elements"]:
                return HTTPStatus.OK, {"value": [el.to_w3c_ref() for el in matches]}
            if not matches:
                return HTTPStatus.NOT_FOUND, self._w3c_error(
                    "no such element",
                    f"Unable to locate element: using={using!r}, value={value!r}",
                )
            return HTTPStatus.OK, {"value": matches[0].to_w3c_ref()}

        if method == "GET" and tail == ["screenshot"]:
            return HTTPStatus.OK, {"value": _PNG_1X1_BASE64}

        if len(tail) >= 3 and tail[0] == "element":
            eid = tail[1]
            elem = session.get_element_by_id(eid)
            if elem is None:
                return HTTPStatus.NOT_FOUND, self._w3c_error(
                    "no such element", f"Unknown element id: {eid!r}"
                )
            action = tail[2:]
            if method == "POST" and action == ["click"]:
                session.click_element(elem)
                return HTTPStatus.OK, {"value": None}
            if method == "POST" and action == ["value"]:
                incoming = ""
                if body is not None:
                    if "text" in body and body["text"] is not None:
                        incoming = str(body["text"])
                    elif isinstance(body.get("value"), list):
                        incoming = "".join(str(ch) for ch in body["value"])
                elem.text = f"{elem.text}{incoming}"
                return HTTPStatus.OK, {"value": None}
            if method == "POST" and action == ["clear"]:
                elem.text = ""
                return HTTPStatus.OK, {"value": None}
            if method == "GET" and action == ["text"]:
                return HTTPStatus.OK, {"value": elem.text}
            if method == "GET" and action == ["displayed"]:
                return HTTPStatus.OK, {"value": elem.displayed}
            if method == "GET" and action == ["enabled"]:
                return HTTPStatus.OK, {"value": elem.enabled}
            if method == "GET" and len(action) == 2 and action[0] == "attribute":
                return HTTPStatus.OK, {"value": elem.get_attribute(action[1])}

        return HTTPStatus.NOT_FOUND, self._w3c_error(
            "unknown command", f"Unsupported route: {method} {path}"
        )
