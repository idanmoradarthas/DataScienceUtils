"""Tests for the Ollama client of the release tooling.

The server is a fake that speaks the real Ollama HTTP API (see ``fake_ollama.py``). These tests check the protocol,
not the quality of any model.
"""

from __future__ import annotations

from pathlib import Path
import re
import socket
import sys
import threading
import time
import types

import pytest

_TESTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_TESTS_DIR.parent / ".github" / "release"))
sys.path.insert(0, str(_TESTS_DIR))
import fake_ollama as fo  # noqa: E402
import llm_client as lc  # noqa: E402


def _plain_server(responder: fo.Responder, **kwargs) -> fo.FakeOllama:
    return fo.FakeOllama(responder, **kwargs)


# ---------------------------------------------------------------- client


def test_server_introspection_reports_capabilities_context_and_loaded_context():
    """show/ps give the declared capabilities, the trained context and the allocated context."""
    with _plain_server(lambda payload, server: fo.reply("ok")) as server:
        client = lc.OllamaClient("fake:1b", host=server.host, num_ctx=2048)
        assert client.version() == "0.0.0-fake"
        assert client.list_models() == ["fake:1b"]
        assert client.capabilities() == ["completion", "thinking"]
        assert client.trained_context_length() == 131072
        assert client.loaded_context_length() is None
        client.chat([{"role": "user", "content": "hi"}])
        assert client.loaded_context_length() == 2048


def test_ensure_ready_rejects_a_missing_model():
    """A model that is not installed is reported with the names that are."""
    with _plain_server(lambda payload, server: fo.reply("ok")) as server:
        client = lc.OllamaClient("other:7b", host=server.host)
        with pytest.raises(lc.LLMError, match="not available"):
            client.ensure_ready()


def test_unreachable_server_raises_llm_error():
    """A closed port is an LLMError, not a raw socket exception."""
    with _plain_server(lambda payload, server: fo.reply("ok")) as server:
        host = server.host
    client = lc.OllamaClient("fake:1b", host=host, timeout=2)
    with pytest.raises(lc.LLMError, match="Cannot reach Ollama"):
        client.version()


def test_chat_sends_options_and_reads_the_servers_numbers():
    """Context size and format go into the request; token counts and durations come back as numbers."""
    answer = fo.reply("hello", prompt_tokens=1000, output_tokens=50)
    with _plain_server(lambda payload, server: answer) as server:
        client = lc.OllamaClient("fake:1b", host=server.host, num_ctx=4096, num_predict=64)
        result = client.chat([{"role": "user", "content": "hi"}], schema={"type": "object"})
        payload = server.requests[0]
        assert payload["options"]["num_ctx"] == 4096
        assert payload["options"]["num_predict"] == 64
        assert payload["stream"] is False
        assert payload["keep_alive"] == "30m"
        assert "tools" not in payload
        assert payload["format"] == {"type": "object"}
        assert (result.content, result.prompt_tokens, result.output_tokens) == ("hello", 1000, 50)
        assert result.prompt_tokens_per_second == pytest.approx(1000.0)
        assert result.output_tokens_per_second == pytest.approx(100.0)
        assert result.load_seconds == pytest.approx(0.5)
        assert client.usage.calls == 1
        assert client.usage.prompt_tokens == 1000


def test_num_thread_is_sent_only_when_it_is_set():
    """A thread count goes into the options; 0 leaves the choice to Ollama and sends nothing."""
    with _plain_server(lambda payload, server: fo.reply("ok")) as server:
        lc.OllamaClient("fake:1b", host=server.host, num_thread=3).chat([{"role": "user", "content": "hi"}])
        lc.OllamaClient("fake:1b", host=server.host).chat([{"role": "user", "content": "hi"}])
        assert server.requests[0]["options"]["num_thread"] == 3
        assert "num_thread" not in server.requests[1]["options"]


def test_chat_options_override_the_defaults_for_one_call():
    """A single call can override num_ctx without touching the client defaults."""
    with _plain_server(lambda payload, server: fo.reply("ok")) as server:
        client = lc.OllamaClient("fake:1b", host=server.host, num_ctx=4096)
        client.chat([{"role": "user", "content": "hi"}], options={"num_ctx": 999})
        assert server.requests[0]["options"]["num_ctx"] == 999
        assert client.num_ctx == 4096


def test_http_errors_carry_status_and_body():
    """A server error becomes an LLMError that keeps the status and the server message."""

    def failing(payload, server):
        raise fo.HttpFailure(500, "model crashed")

    with _plain_server(failing) as server:
        with pytest.raises(lc.LLMError) as caught:
            lc.OllamaClient("fake:1b", host=server.host).chat([{"role": "user", "content": "hi"}])
    assert caught.value.status == 500
    assert "model crashed" in caught.value.body


def test_a_reply_that_is_not_a_json_object_is_an_llm_error():
    """Callers only expect LLMError from the client, so a list or a number is reported the same way."""
    with _plain_server(lambda payload, server: [1, 2]) as server:
        with pytest.raises(lc.LLMError, match="expected an object"):
            lc.OllamaClient("fake:1b", host=server.host).chat([{"role": "user", "content": "hi"}])


def test_an_error_body_that_cannot_be_read_still_gives_an_llm_error_with_the_status():
    """The connection breaks while the server's error text is read: the status is kept, the body is empty."""
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    listener.settimeout(5)

    def read_until(connection: socket.socket, done) -> bytes | None:
        """Read from the client until ``done(data)``; None when the client closed the connection first."""
        data = b""
        while not done(data):
            chunk = connection.recv(4096)
            if not chunk:
                return None
            data += chunk
        return data

    def serve() -> None:
        connection, _ = listener.accept()
        with connection:
            connection.settimeout(5)
            request = read_until(connection, lambda data: b"\r\n\r\n" in data)
            if request is None:
                return
            head, _, body = request.partition(b"\r\n\r\n")
            length = int(re.search(rb"content-length:\s*(\d+)", head, re.IGNORECASE).group(1))
            if read_until(connection, lambda data: len(body + data) >= length) is None:
                return
            connection.sendall(
                b"HTTP/1.1 500 Internal Server Error\r\nContent-Length: 100\r\nConnection: close\r\n\r\ncut"
            )

    worker = threading.Thread(target=serve, daemon=True)
    worker.start()
    try:
        client = lc.OllamaClient("fake:1b", host=f"127.0.0.1:{listener.getsockname()[1]}", timeout=5)
        with pytest.raises(lc.LLMError) as caught:
            client.chat([{"role": "user", "content": "hi"}])
    finally:
        listener.close()
        worker.join(timeout=5)
    assert (caught.value.status, caught.value.body) == (500, "")


def test_a_fake_server_that_was_never_started_can_be_stopped():
    """``shutdown`` waits for a serving loop; stopping a server that never served must not wait forever."""
    server = fo.FakeOllama(lambda payload, server: fo.reply("ok"))
    worker = threading.Thread(target=server.stop, daemon=True)
    worker.start()
    worker.join(timeout=5)
    assert not worker.is_alive()
    server.stop()  # a second stop is harmless


def test_the_think_flag_is_dropped_when_the_server_rejects_it():
    """Models without thinking answer 400 to ``think``; the client repeats the request without the flag."""

    def responder(payload, server):
        if "think" in payload:
            raise fo.HttpFailure(400, '"fake:1b" does not support thinking (think)')
        return fo.reply("ok")

    with _plain_server(responder) as server:
        client = lc.OllamaClient("fake:1b", host=server.host, think=True)
        assert client.chat([{"role": "user", "content": "hi"}]).content == "ok"
        assert client.think is None
        assert ["think" in payload for payload in server.requests] == [True, False]


def test_the_request_without_think_gets_only_the_time_that_is_left(monkeypatch: pytest.MonkeyPatch):
    """The first request can use almost all of the time; the repeated one has what remains, or does not start."""
    seen: list[float | None] = []

    def responder(payload, server):
        if "think" in payload:
            raise fo.HttpFailure(400, '"fake:1b" does not support thinking (think)')
        return fo.reply("ok")

    with _plain_server(responder) as server:
        client = lc.OllamaClient("fake:1b", host=server.host, think=True)
        real = client._request  # noqa: SLF001

        def spy(path, payload=None, *, timeout=None):
            seen.append(timeout)
            return real(path, payload, timeout=timeout)

        client._request = spy  # noqa: SLF001
        times = [100.0, 149.0]  # the deadline is 150: the first request used 49 s, one second is left for the retry
        monkeypatch.setattr(
            lc, "time", types.SimpleNamespace(monotonic=lambda: times.pop(0) if len(times) > 1 else times[0])
        )
        assert client.chat([{"role": "user", "content": "q"}], timeout=50, deadline=150.0).content == "ok"
    assert seen == [50, pytest.approx(1.0)]


def test_the_request_without_think_does_not_start_after_the_deadline(monkeypatch: pytest.MonkeyPatch):
    """With no time left the error of the first request ends the call and no second request is sent."""

    def responder(payload, server):
        raise fo.HttpFailure(400, '"fake:1b" does not support thinking (think)')

    with _plain_server(responder) as server:
        client = lc.OllamaClient("fake:1b", host=server.host, think=True)
        monkeypatch.setattr(lc, "time", types.SimpleNamespace(monotonic=lambda: 151.0))
        with pytest.raises(lc.LLMError, match="time limit is reached before the request without 'think'"):
            client.chat([{"role": "user", "content": "q"}], deadline=150.0)
        assert len(server.requests) == 1
        assert client.think is True  # nothing was changed: the flag is only dropped for a request that is sent


def test_chat_json_retries_once_with_the_problems_and_counts_it():
    """An invalid answer is sent back with the list of problems; the second answer is accepted."""
    answers = iter([fo.reply("not json"), fo.reply('{"n": 3}')])
    with _plain_server(lambda payload, server: next(answers)) as server:
        client = lc.OllamaClient("fake:1b", host=server.host)
        schema = {"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]}
        assert client.chat_json("system", "user", schema) == {"n": 3}
        retry = server.requests[1]["messages"]
        assert retry[-2] == {"role": "assistant", "content": "not json"}
        assert "rejected" in retry[-1]["content"]
        assert (client.usage.calls, client.usage.retries, client.usage.failures) == (2, 1, 0)


def test_chat_json_fails_after_the_attempts_and_hints_at_cut_off_output():
    """Two invalid answers raise LLMError; an answer cut at the token limit says so in the retry."""
    answers = iter([fo.reply('{"n": ', done_reason="length"), fo.reply("[]")])
    with _plain_server(lambda payload, server: next(answers)) as server:
        client = lc.OllamaClient("fake:1b", host=server.host)
        schema = {"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]}
        with pytest.raises(lc.LLMError, match="no valid JSON"):
            client.chat_json("system", "user", schema)
        assert "cut off" in server.requests[1]["messages"][-1]["content"]
        assert client.usage.failures == 1


ANSWER_SCHEMA = {"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]}


def _retry_after_a_bad_answer(prompt_tokens: int, output_tokens: int):
    """Ask for JSON in a 8192-token window with room for 1024 answer tokens; the first answer is never valid."""
    with _plain_server(
        lambda payload, server: fo.reply("oops", prompt_tokens=prompt_tokens, output_tokens=output_tokens)
    ) as server:
        client = lc.OllamaClient("fake:1b", host=server.host, num_ctx=8192, num_predict=1024)
        with pytest.raises(lc.LLMError) as caught:
            client.chat_json_messages([{"role": "user", "content": "question"}], ANSWER_SCHEMA)
    return server.requests, str(caught.value)


def test_the_retry_repeats_the_rejected_answer_only_when_it_fits_the_window():
    """Ollama drops the start of a prompt that is too long, so the corrective retry is sized before it is sent."""
    requests, _ = _retry_after_a_bad_answer(prompt_tokens=2000, output_tokens=800)
    assert [message["role"] for message in requests[1]["messages"]] == ["user", "assistant", "user"]
    requests, _ = _retry_after_a_bad_answer(prompt_tokens=6500, output_tokens=800)  # the answer would not fit
    assert [message["role"] for message in requests[1]["messages"]] == ["user", "user"]
    assert requests[1]["messages"][-1]["content"].startswith("Your previous answer was rejected")


def test_no_retry_is_sent_when_not_even_the_correction_fits_the_window():
    """A prompt that is already at the limit cannot take another message: stop with a clear reason."""
    requests, message = _retry_after_a_bad_answer(prompt_tokens=7150, output_tokens=800)
    assert len(requests) == 1
    assert "after 1 attempt(s)" in message
    assert "no room left in the context window" in message


def test_a_third_attempt_is_sized_from_the_original_conversation_not_from_the_second_request():
    """Every corrective request is rebuilt from the original messages, so the first correction does not count."""

    def responder(payload, server):
        reported = 6000 if len(payload["messages"]) == 1 else 7150  # the longer request reads 1150 tokens more
        return fo.reply("oops", prompt_tokens=reported, output_tokens=800)

    with _plain_server(responder) as server:
        client = lc.OllamaClient("fake:1b", host=server.host, num_ctx=8192, num_predict=1024)
        with pytest.raises(lc.LLMError) as caught:
            client.chat_json_messages([{"role": "user", "content": "question"}], ANSWER_SCHEMA, attempts=3)
    assert [len(request["messages"]) for request in server.requests] == [1, 3, 3]
    assert "after 3 attempt(s)" in str(caught.value)
    assert "no room left" not in str(caught.value)


@pytest.mark.parametrize("message", ["text", "", [], 0, 7, False], ids=repr)
def test_a_reply_message_that_is_not_an_object_is_an_llm_error(message):
    """``message`` must be an object like the rest of the reply, whatever the value is."""
    with _plain_server(lambda payload, server: {"message": message, "done": True}) as server:
        client = lc.OllamaClient("fake:1b", host=server.host)
        with pytest.raises(lc.LLMError, match="not an object"):
            client.chat([{"role": "user", "content": "hi"}])


@pytest.mark.parametrize(
    ("reply", "content"),
    [
        ({"message": {"role": "assistant", "content": "ok"}, "done": True}, "ok"),
        ({"message": None, "done": True}, ""),
        ({"done": True}, ""),
    ],
    ids=["a message", "null message", "no message"],
)
def test_a_reply_without_a_message_is_an_empty_answer_not_an_error(reply, content):
    """Absent and ``null`` mean "nothing here"; only a value of the wrong type is a broken reply."""
    with _plain_server(lambda payload, server: reply) as server:
        client = lc.OllamaClient("fake:1b", host=server.host)
        result = client.chat([{"role": "user", "content": "hi"}])
    assert result.content == content


def test_json_inside_a_code_fence_is_accepted():
    """Some models wrap the JSON in a Markdown fence."""
    assert lc.parse_json('```json\n{"a": 1}\n```') == {"a": 1}


@pytest.mark.parametrize(
    ("schema", "value", "fragment"),
    [
        ({"type": "object", "required": ["a"]}, {}, "missing required field 'a'"),
        ({"type": "array", "minItems": 2}, [1], "at least 2"),
        ({"type": "array", "maxItems": 1}, [1, 2], "at most 1"),
        ({"type": "string", "minLength": 3}, "ab", "shorter than 3"),
        ({"type": "string", "enum": ["x"]}, "y", "must be one of"),
        ({"type": "integer"}, True, "expected an integer"),
        ({"type": "object", "properties": {"a": {"type": "array", "items": {"type": "string"}}}}, {"a": [1]}, "$.a[0]"),
    ],
)
def test_validate_schema_reports_the_problem_with_its_path(schema, value, fragment):
    """The schema subset reports readable errors with the location."""
    assert any(fragment in error for error in lc.validate_schema(schema, value))
    assert lc.validate_schema({"type": "string"}, "fine") == []


def test_a_deadline_that_has_passed_stops_the_call_before_the_first_request():
    """No request is sent when the time of the run is already used up; it counts as a failure."""
    with _plain_server(lambda payload, server: fo.reply('{"n": 1}')) as server:
        client = lc.OllamaClient("fake:1b", host=server.host)
        with pytest.raises(lc.LLMError, match="time limit is reached before the first request"):
            client.chat_json_messages([{"role": "user", "content": "q"}], ANSWER_SCHEMA, deadline=time.monotonic() - 1)
        assert server.requests == []
        assert client.usage.failures == 1


def test_no_second_attempt_starts_after_the_deadline(monkeypatch: pytest.MonkeyPatch):
    """The clock is read before each attempt; after the first invalid answer the time is up, so the call stops."""
    clock = iter([100.0, 100.0, 100.0, 111.0, 111.0, 111.0])  # the deadline is 110; the second attempt finds 111
    monkeypatch.setattr(lc, "time", types.SimpleNamespace(monotonic=lambda: next(clock)))
    with _plain_server(lambda payload, server: fo.reply("oops")) as server:
        client = lc.OllamaClient("fake:1b", host=server.host)
        with pytest.raises(lc.LLMError, match="no time left for another attempt"):
            client.chat_json_messages([{"role": "user", "content": "q"}], ANSWER_SCHEMA, deadline=110.0)
        assert len(server.requests) == 1


def test_every_request_gets_only_the_time_that_is_left_until_the_deadline():
    """The timeout of each request is what remains, so two attempts together cannot pass the deadline."""
    seen: list[float | None] = []
    with _plain_server(lambda payload, server: fo.reply("oops")) as server:
        client = lc.OllamaClient("fake:1b", host=server.host, timeout=9999)
        real = client._request  # noqa: SLF001

        def spy(path, payload=None, *, timeout=None):
            seen.append(timeout)
            return real(path, payload, timeout=timeout)

        client._request = spy  # noqa: SLF001
        with pytest.raises(lc.LLMError):
            client.chat_json_messages([{"role": "user", "content": "q"}], ANSWER_SCHEMA, deadline=time.monotonic() + 50)
    assert len(seen) == 2
    assert seen[0] is not None
    assert seen[1] is not None
    assert 0 < seen[1] <= seen[0] + 1e-9
    assert seen[0] <= 50 + 1e-9
