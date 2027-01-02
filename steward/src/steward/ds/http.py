"""Local HTTP front for the first-phase DS service."""

from __future__ import annotations

import json
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from steward.ds.errors import DsError
from steward.ds.service import DsService
from steward.net import address_in_use


class DsServer:
    """Serve DS v1 routes on one local port.

    :param service: catalogue implementation.
    :param host: bind address; first phase uses loopback.
    :param port: TCP port; ``0`` asks the OS for a free port.
    """

    def __init__(self, service: DsService, host: str = "127.0.0.1", port: int = 7430):
        self.service = service
        self.host = host
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                return

            def do_GET(self):  # noqa: N802 - http.server naming
                server._dispatch(self, "GET")

            def do_POST(self):  # noqa: N802 - http.server naming
                server._dispatch(self, "POST")

        self._httpd = ThreadingHTTPServer((host, port), Handler)
        self._httpd.daemon_threads = True
        self._thread: threading.Thread | None = None

    @property
    def port(self) -> int:
        return self._httpd.server_address[1]

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def start(self) -> DsServer:
        """Start the server thread.

        :returns: this server.
        """
        self._thread = threading.Thread(target=self._httpd.serve_forever, name="steward-ds", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        """Stop the server and release the port."""
        if self._thread is not None:
            self._httpd.shutdown()
            self._thread = None
        self._httpd.server_close()

    def serve_forever(self) -> None:
        """Block on the serving thread of a CLI process."""
        self._httpd.serve_forever()

    def _dispatch(self, handler: BaseHTTPRequestHandler, method: str) -> None:
        request_id = f"req-{uuid.uuid4().hex[:10]}"
        parsed = urlparse(handler.path)
        query = {key: values[-1] for key, values in parse_qs(parsed.query).items()}
        actor = handler.headers.get("X-Steward-Actor")
        purpose = handler.headers.get("X-Steward-Purpose")
        idem = handler.headers.get("Idempotency-Key")
        body: Any = None
        length = int(handler.headers.get("Content-Length") or 0)
        if length:
            raw = handler.rfile.read(length)
            try:
                body = json.loads(raw)
            except json.JSONDecodeError:
                self._send_error(handler, request_id, DsError(400, "invalid_request", "invalid JSON body"))
                return
        try:
            status, payload, content_type = self._route(method, parsed.path, query, actor, purpose, idem, body)
        except DsError as exc:
            self._send_error(handler, request_id, exc)
            return
        if isinstance(payload, (bytes, bytearray)):
            handler.send_response(status)
            handler.send_header("Content-Type", content_type)
            handler.send_header("Content-Length", str(len(payload)))
            handler.end_headers()
            handler.wfile.write(payload)
            return
        if isinstance(payload, dict):
            payload = {"requestId": request_id, **payload}
        data = json.dumps(payload, ensure_ascii=False).encode()
        handler.send_response(status)
        handler.send_header("Content-Type", "application/json")
        handler.send_header("Content-Length", str(len(data)))
        handler.end_headers()
        handler.wfile.write(data)

    def _route(
        self,
        method: str,
        path: str,
        query: dict[str, str],
        actor: str | None,
        purpose: str | None,
        idem: str | None,
        body: Any,
    ) -> tuple[int, Any, str]:
        service = self.service
        if method == "GET" and path == "/v1/health":
            return 200, {"ok": True, "service": "steward-ds"}, "application/json"
        if method == "POST" and path == "/v1/maps/observations":
            return 200, service.submit_observation(actor or "", purpose, body, idem), "application/json"
        if method == "POST" and path == "/v1/maps/query":
            return 200, service.query_maps(actor or "", purpose, body), "application/json"
        if method == "POST" and path == "/v1/isa/resolve":
            return 200, service.resolve_isa(actor or "", purpose, body), "application/json"
        if method == "POST" and path == "/v1/releases":
            status, payload = service.submit_release(actor or "", purpose, body, idem)
            return status, payload, "application/json"
        if method == "POST" and path.startswith("/v1/releases/") and path.endswith("/approve"):
            release_id = path[len("/v1/releases/") : -len("/approve")]
            return 200, service.approve_release(actor or "", release_id), "application/json"
        if method == "GET" and path.startswith("/v1/objects/"):
            data, content_type = service.get_object(actor or "", path[len("/v1/objects/") :])
            return 200, data, content_type
        if method == "POST" and path == "/v1/conversations":
            return 200, service.create_conversation(actor or "", body, idem), "application/json"
        if method == "POST" and path.startswith("/v1/conversations/") and path.endswith("/messages"):
            conversation_id = path[len("/v1/conversations/") : -len("/messages")]
            return 200, service.post_message(actor or "", conversation_id, body, idem), "application/json"
        if method == "GET" and path.startswith("/v1/conversations/") and path.endswith("/messages"):
            conversation_id = path[len("/v1/conversations/") : -len("/messages")]
            return 200, service.list_messages(actor or "", conversation_id, query.get("after")), "application/json"
        if method == "POST" and path.startswith("/v1/conversations/") and path.endswith("/claims"):
            conversation_id = path[len("/v1/conversations/") : -len("/claims")]
            return 200, service.claim_message(actor or "", conversation_id, body, idem), "application/json"
        raise DsError(404, "not_found", f"no route {method} {path}")

    def _send_error(self, handler: BaseHTTPRequestHandler, request_id: str, exc: DsError) -> None:
        payload = {
            "requestId": request_id,
            "error": {"code": exc.code, "message": exc.message, "retryable": exc.retryable},
        }
        data = json.dumps(payload, ensure_ascii=False).encode()
        handler.send_response(exc.status)
        handler.send_header("Content-Type", "application/json")
        handler.send_header("Content-Length", str(len(data)))
        handler.end_headers()
        handler.wfile.write(data)


def serve(data_dir: Path, host: str = "127.0.0.1", port: int = 7430) -> None:
    """Run DS until interrupted.

    :param data_dir: object directory.
    :param host: bind address.
    :param port: TCP port.
    """
    service = DsService(data_dir)
    try:
        httpd_server = DsServer(service, host=host, port=port)
    except OSError as exc:
        if address_in_use(exc):
            raise SystemExit(f"steward ds: port {port} is already in use") from None
        raise
    print(f"steward ds listening on {httpd_server.url}", flush=True)
    try:
        httpd_server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd_server.stop()
