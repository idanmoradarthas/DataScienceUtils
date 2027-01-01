"""A fake Ollama server for tests: the real HTTP API on a local port, with a scriptable "model" behind it.

It checks the client and the generator against the protocol (endpoints, schema ``format``, token counts, durations,
silent truncation), not against model quality, which only a real model can show.
"""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
from typing import Any, Callable

NANOSECONDS = 1_000_000_000


def reply(
    content: str = "",
    *,
    prompt_tokens: int = 100,
    output_tokens: int = 20,
    done_reason: str = "stop",
) -> dict[str, Any]:
    """Build a ``/api/chat`` response with server-style counts and durations."""
    return {
        "model": "fake",
        "message": {"role": "assistant", "content": content},
        "done": True,
        "done_reason": done_reason,
        "prompt_eval_count": prompt_tokens,
        "eval_count": output_tokens,
        "load_duration": NANOSECONDS // 2,
        "prompt_eval_duration": max(prompt_tokens, 1) * NANOSECONDS // 1000,
        "eval_duration": max(output_tokens, 1) * NANOSECONDS // 100,
        "total_duration": 2 * NANOSECONDS,
    }


def _is_repair(payload: dict[str, Any]) -> bool:
    """Return True for the repair request: the conversation ends with the follow-up that the generator builds."""
    import prompts  # noqa: PLC0415 - the test modules put .github/release on the path before they import this one

    last = str((payload.get("messages") or [{}])[-1].get("content") or "")
    return last.startswith(prompts.REPAIR_TEMPLATE.split("{problems}")[0])


class HttpFailure(Exception):
    """Raised by a responder to make the server answer with an HTTP error."""

    def __init__(self, status: int, message: str, *, raw: bool = False) -> None:
        """Keep the status and the error text the server will send (``raw``: as the whole body, not inside JSON)."""
        super().__init__(message)
        self.status = status
        self.message = message
        self.raw = raw


Responder = Callable[[dict[str, Any], "FakeOllama"], dict[str, Any]]


class FakeOllama:
    """Run the fake server in a thread; use as a context manager. ``host`` is ``127.0.0.1:<port>``."""

    def __init__(
        self,
        responder: Responder,
        *,
        models: tuple[str, ...] = ("fake:1b",),
        capabilities: tuple[str, ...] = ("completion", "thinking"),
        trained_context: int = 131072,
    ) -> None:
        """Configure the server; nothing listens until :meth:`start`."""
        self.responder = responder
        self.models = models
        self.capabilities = list(capabilities)
        self.trained_context = trained_context
        self.requests: list[dict[str, Any]] = []
        self.created: list[dict[str, Any]] = []
        self.create_status = "success"
        self.last_num_ctx = 0
        self.max_window: int | None = None
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_args: Any) -> None:  # silence the test output
                return

            def _send(self, status: int, body: dict[str, Any] | str) -> None:
                data = (body if isinstance(body, str) else json.dumps(body)).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self) -> None:  # noqa: N802 - http.server API
                if self.path == "/api/version":
                    self._send(200, {"version": "0.0.0-fake"})
                elif self.path == "/api/tags":
                    self._send(200, {"models": [{"name": name} for name in outer.models]})
                elif self.path == "/api/ps":
                    loaded = min(outer.last_num_ctx, outer.max_window or outer.last_num_ctx)
                    models = [{"name": outer.models[0], "context_length": loaded}] if loaded else []
                    self._send(200, {"models": models})
                else:
                    self._send(404, {"error": "not found"})

            def do_POST(self) -> None:  # noqa: N802 - http.server API
                payload = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                if self.path == "/api/show":
                    self._send(
                        200,
                        {
                            "capabilities": outer.capabilities,
                            "details": {"family": "fake", "parameter_size": "1B", "quantization_level": "Q4_K_M"},
                            "model_info": {"fake.context_length": outer.trained_context},
                        },
                    )
                elif self.path == "/api/create":
                    outer.created.append(payload)
                    self._send(200, {"status": outer.create_status})
                elif self.path == "/api/chat":
                    outer.requests.append(payload)
                    outer.last_num_ctx = int((payload.get("options") or {}).get("num_ctx") or 0)
                    try:
                        self._send(200, outer.responder(payload, outer))
                    except HttpFailure as failure:
                        self._send(failure.status, failure.message if failure.raw else {"error": failure.message})
                else:
                    self._send(404, {"error": "not found"})

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._started = False

    @property
    def host(self) -> str:
        """Return ``127.0.0.1:<port>``."""
        return f"127.0.0.1:{self._server.server_address[1]}"

    def start(self) -> FakeOllama:
        """Start serving."""
        self._thread.start()
        self._started = True
        return self

    def stop(self) -> None:
        """Stop serving and release the port; safe to call when the server was never started, or twice."""
        if self._started:  # ``shutdown`` waits for ``serve_forever``: it blocks forever on a server never started
            self._started = False
            self._server.shutdown()
            self._thread.join(timeout=5)
        self._server.server_close()

    def __enter__(self) -> FakeOllama:
        """Start the server for a ``with`` block."""
        return self.start()

    def __exit__(self, *_exc: object) -> None:
        """Stop the server."""
        self.stop()


class ScriptedModel:
    """A deterministic stand-in for a model that understands the generator prompts.

    * ``chars_per_token`` and ``max_window`` emulate the tokenizer and an Ollama that silently keeps only the last
      ``max_window`` tokens of a prompt (and reports that many in ``prompt_eval_count``);
    * ``notes`` is the JSON it returns for the release-notes schema;
    * ``repair`` is what it returns for a repair request (a schema with only some parts of the notes): the parts it
      has an entry for, and the parts of ``notes`` for the others.
    """

    def __init__(
        self,
        *,
        chars_per_token: float = 3.0,
        max_window: int | None = None,
        notes: dict[str, Any] | None = None,
        repair: dict[str, Any] | None = None,
        prompt_tokens_override: int | None = None,
    ) -> None:
        """Store the behavior; the model itself has no state besides the request log of its server."""
        self.chars_per_token = chars_per_token
        self.max_window = max_window
        self.notes = notes or {}
        self.repair = repair or {}
        self.prompt_tokens_override = prompt_tokens_override

    def __call__(self, payload: dict[str, Any], server: FakeOllama) -> dict[str, Any]:
        """Answer one chat request."""
        options = payload.get("options") or {}
        window = int(options.get("num_ctx") or 4096)
        if self.max_window:
            server.max_window = self.max_window
            window = min(window, self.max_window)
        text = "\n".join(str(message.get("content") or "") for message in payload["messages"])
        tokens = int(len(text) / self.chars_per_token) + 20
        prompt_tokens = self.prompt_tokens_override or min(tokens, window)
        schema = payload.get("format")
        if isinstance(schema, dict):
            return reply(json.dumps(self._structured(schema, _is_repair(payload))), prompt_tokens=prompt_tokens)
        return reply("ok", prompt_tokens=prompt_tokens)

    def _structured(self, schema: dict[str, Any], repair: bool) -> Any:
        """Return JSON for the schemas the generator uses: the whole notes (draft) or some parts of them (repair)."""
        properties = list(schema.get("properties", {}))
        if not repair and "release_title" in properties and len(properties) > 1 and len(schema.get("required", [])) > 1:
            return self.notes
        return {name: self.repair.get(name, self.notes.get(name)) for name in properties}
