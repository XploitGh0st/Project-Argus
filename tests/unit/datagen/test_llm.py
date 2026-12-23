import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from argus.datagen.llm import LLMClient, LLMError, RequestRejectedError, SamplingParams, request_key

MESSAGES = [{"role": "user", "content": "hello"}]


@pytest.fixture()
def server():
    """A local HTTP server; ``state`` holds the answers to send and the requests seen."""
    state = {"answers": [], "requests": []}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            state["requests"].append((self.path, json.loads(body)))
            status, document = state["answers"].pop(0)
            payload = json.dumps(document).encode()
            self.send_response(status)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args):
            pass

    httpd = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    state["url"] = f"http://127.0.0.1:{httpd.server_port}/"
    yield state
    httpd.shutdown()
    httpd.server_close()


def _answer(text):
    return 200, {
        "choices": [{"message": {"content": text}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 7, "completion_tokens": 3},
    }


def test_replies_are_cached(server, tmp_path):
    server["answers"] = [_answer("hi")]
    client = LLMClient("m", tmp_path, server["url"])
    first = client.chat(MESSAGES, SamplingParams(), 5)
    assert (first.text, first.cached, first.completion_tokens) == ("hi", False, 3)
    path, body = server["requests"][0]
    assert path == "/v1/chat/completions"
    assert (body["seed"], body["messages"]) == (5, MESSAGES)
    # The second call, and one without any server, read the file.
    assert client.chat(MESSAGES, SamplingParams(), 5).cached
    offline = LLMClient("m", tmp_path).chat(MESSAGES, SamplingParams(), 5)
    assert (offline.text, offline.key) == ("hi", first.key)
    stored = json.loads((tmp_path / f"{first.key}.json").read_text(encoding="utf-8"))
    assert stored["messages"] == MESSAGES and stored["model"] == "m"
    assert len(server["requests"]) == 1


def test_the_key_covers_the_whole_request():
    base = request_key("m", MESSAGES, SamplingParams(), 1)
    assert base == request_key("m", MESSAGES, SamplingParams(), 1)
    others = {
        request_key("n", MESSAGES, SamplingParams(), 1),
        request_key("m", MESSAGES, SamplingParams(), 2),
        request_key("m", MESSAGES, SamplingParams(temperature=0.1), 1),
        request_key("m", [{"role": "user", "content": "x"}], SamplingParams(), 1),
    }
    assert len(others | {base}) == 5


def test_errors(server, tmp_path):
    client = LLMClient("m", tmp_path, server["url"], retries=1)
    server["answers"] = [(500, {"error": "context too long"})]
    with pytest.raises(LLMError, match="HTTP 500.*context too long"):
        client.chat(MESSAGES, SamplingParams(), 1)
    server["answers"] = [(400, {"error": "too long"})]
    with pytest.raises(RequestRejectedError, match="HTTP 400"):
        client.chat(MESSAGES, SamplingParams(), 1)
    server["answers"] = [(200, {"nothing": 1})]
    with pytest.raises(LLMError, match="unexpected reply"):
        client.chat(MESSAGES, SamplingParams(), 1)
    with pytest.raises(LLMError, match="no server"):
        LLMClient("m", tmp_path).chat(MESSAGES, SamplingParams(), 1)
    with pytest.raises(LLMError, match="not usable"):
        LLMClient("m", tmp_path, "http://127.0.0.1:9", retries=1).chat(
            MESSAGES, SamplingParams(), 1
        )
    with pytest.raises(ValueError, match="not an HTTP"):
        LLMClient("m", tmp_path, "file:///etc/passwd")
    assert list(tmp_path.iterdir()) == []
