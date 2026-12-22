"""HTTP client used for thr capability operator """

import json
import math
import time
from collections.abc import Iterator
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

class ApiError(RuntimeError):
    def __init__(self, message: str, *, status_code: int | None = None, retryable: bool = False,code: str | None = None, details: dict | None = None):
        super().__init__(message)
        self.status_code = status_code
        self.retryable = retryable
        self.code = code
        self.details = details or {}

class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None

class Client:
    MAX_SSE_EVENT_BYTES = 64 * 1024 # 64kb

    def __init__(self, endpoint: str, token: str, *, timeout: float = 15,max_retries: int = 2, retry_backoff: float = 0.2):
        parsed = urlsplit(endpoint)
        try: port = parsed.port
        except ValueError as error: raise ValueError("Endpoint URL has an invalid port") from error
        local = parsed.hostname in {"localhost", "127.0.0.1", "::1"}
        if (not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment or parsed.path not in {"", "/"} or not (parsed.scheme == "https" or (parsed.scheme == "http" and local))): raise ValueError("Remote endpoints are HTTPS ONLY")
        if port is not None and port < 1: raise ValueError("Endpoint URL port must be positive")
        if not 32 <= len(token) <= 256 or not token.isascii(): raise ValueError("Invalid administrator token provided")
        try: valid_timeout = not isinstance(timeout, bool) and isinstance(timeout, (int, float)) and math.isfinite(timeout) and timeout > 0
        except OverflowError: valid_timeout = False
        if not valid_timeout: raise ValueError("Request timeout must be a positive finite number")
        if not 0 <= max_retries <= 5 or not 0 <= retry_backoff <= 2: raise ValueError("Configure upto max 5 retries and max 2s of backoff")
        self.origin = endpoint.rstrip("/")
        self.token = token
        self.timeout = timeout
        self.max_retries = max_retries
        self.retry_backoff = retry_backoff
        self.opener = build_opener(_NoRedirect())

    def request(self, method: str, route: str, *, query: dict | None = None, body: dict | None = None,idempotency_key: str | None = None) -> dict | list | None:
        if not route.startswith("/") or "\r" in route or "\n" in route: raise ValueError("Absolute full path is required")
        url = f"{self.origin}/api/v1{route}"
        if query:
            equery = urlencode({key: value for key, value in query.items() if value is not None})
            if equery: url = f"{url}?{equery}"
        data = None if body is None else json.dumps(body).encode()
        if data is not None and len(data) > 1_000_000: raise ValueError("API request body > 1 MB")
        headers = {"Authorization": f"Bearer {self.token}", "Accept": "application/json"}
        if data is not None: headers["Content-Type"] = "application/json"
        if idempotency_key: headers["Idempotency-Key"] = idempotency_key
        retry_safe = method.upper() in {"GET", "HEAD", "OPTIONS"} or (method.upper() == "POST" and bool(idempotency_key))
        for attempt in range(self.max_retries + 1):
            req = Request(url, data=data, method=method, headers=headers)
            try:
                with self.opener.open(req, timeout=self.timeout) as response: payload = response.read(1_000_001)
            except HTTPError as error:
                try:
                    payload = error.read(65_537)
                    detail, code, details = _http_error_data(payload)
                finally: error.close()
                retryable = error.code in {429, 503}
                if retry_safe and retryable and attempt < self.max_retries:
                    time.sleep(min(2.0, self.retry_backoff * (2 ** attempt)))
                    continue
                raise ApiError(f"HTTP {error.code}: {detail}", status_code=error.code,retryable=retryable, code=code, details=details) from None
            except (OSError, URLError, TimeoutError) as error:
                if retry_safe and attempt < self.max_retries:
                    time.sleep(min(2.0, self.retry_backoff * (2 ** attempt)))
                    continue
                raise ApiError(f"Controller request failed: {type(error).__name__}", retryable=True) from None
            break
        if len(payload) > 1_000_000: raise ApiError("API response > 1 MB")
        return json.loads(payload) if payload else None

    def stream_sse(self, route: str, *, query: dict | None = None,last_event_id: str | None = None) -> Iterator[dict]:
        """Read bounded JSON SSE messages, closing the iter closes the response"""
        if not route.startswith("/") or "\r" in route or "\n" in route: raise ValueError("Absolute full path is required")
        if last_event_id is not None and (len(last_event_id) > 128 or not last_event_id.isascii() or any(char in last_event_id for char in "\r\n\0")): raise ValueError("Invalid Last-Event-ID value")
        url = f"{self.origin}/api/v1{route}"
        if query:
            equery = urlencode({key: value for key, value in query.items() if value is not None})
            if equery: url = f"{url}?{equery}"
        headers = {"Authorization": f"Bearer {self.token}", "Accept": "text/event-stream","Cache-Control": "no-cache"}
        if last_event_id is not None: headers["Last-Event-ID"] = last_event_id
        request = Request(url, headers=headers)
        def messages() -> Iterator[dict]:
            event_id = None
            event_type = "message"
            data_lines = []
            event_size = 0
            try: resp = self.opener.open(request, timeout=self.timeout)
            except HTTPError as err:
                try:
                    payload = err.read(65_537)
                    detail, code, details = _http_error_data(payload)
                finally: err.close()
                raise ApiError(f"HTTP {err.code}: {detail}", status_code=err.code,retryable=err.code in {429, 503}, code=code, details=details) from None

            except (OSError, URLError, TimeoutError) as err: raise ApiError(f"Controller stream failed: {type(err).__name__}", retryable=True)
            try:
                while True:
                    raw = resp.readline(self.MAX_SSE_EVENT_BYTES + 1)
                    if len(raw) > self.MAX_SSE_EVENT_BYTES: raise ApiError("SSE event line > 64 KB")
                    if not raw:
                        if data_lines: yield self._decode_sse(event_id, event_type, data_lines)
                        return
                    event_size += len(raw)
                    if event_size > self.MAX_SSE_EVENT_BYTES: raise ApiError("SSE event > 64 KB")
                    try: line = raw.decode("utf-8").rstrip("\r\n")
                    except UnicodeDecodeError as e: raise ApiError("SSE event is not UTF-8") from e
                    if not line:
                        if data_lines: yield self._decode_sse(event_id, event_type, data_lines)
                        event_type = "message"
                        data_lines = []
                        event_size = 0
                        continue
                    if line.startswith(":"): continue
                    field, sep, value = line.partition(":")
                    if sep and value.startswith(" "): value = value[1:]
                    if field == "id" and "\0" not in value: event_id = value
                    elif field == "event": event_type = value
                    elif field == "data": data_lines.append(value)
            except (OSError, TimeoutError) as e: raise ApiError(f"Controller stream failed: {type(e).__name__}", retryable=True) from None
            finally: resp.close()
        return messages()

    @staticmethod
    def _decode_sse(event_id: str | None, event_type: str, data_lines: list[str]) -> dict:
        try: data = json.loads("\n".join(data_lines))
        except (json.JSONDecodeError, RecursionError) as e: raise ApiError("Invalid SSE event JSON") from e
        if not isinstance(data, dict): raise ApiError("SSE data must bw JSON")
        return {"id": event_id, "event": event_type, "data": data}

def _http_error_data(payload: bytes) -> tuple[str, str | None, dict]:
    try:
        doc = json.loads(payload)
        error = doc.get("error", {}) if isinstance(doc, dict) else {}
        if not isinstance(error, dict): error = {}
        message = error.get("message", "Controller rejected the request")
        code = error.get("code")
        details = error.get("details", {})
        return (message if isinstance(message, str) else "Controller rejected the request",code if isinstance(code, str) else None,details if isinstance(details, dict) else {})
    except (ValueError, RecursionError): return "Controller returned an HTTP error", None, {}
