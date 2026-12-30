import argparse
import json
import os
import signal
import subprocess
import sys
import time
from contextlib import ExitStack, contextmanager
from functools import partial
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Condition, Lock
from time import perf_counter
from urllib.parse import urlparse
import urllib.error
import urllib.request

import numpy as np
from openai import APIError, BadRequestError, OpenAI

from .documents import DOCUMENTS

_STATIC = Path(__file__).with_name("static")
_ASSETS = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/static/style.css": ("style.css", "text/css; charset=utf-8"),
    "/static/demo.js": ("demo.js", "text/javascript; charset=utf-8"),
    "/static/logo.png": ("logo.png", "image/png"),
    "/static/pandora-mark.svg": ("pandora-mark.svg", "image/svg+xml"),
}
_DEFAULT_API_BASE = "http://127.0.0.1:7861/v1"
_WARMUP_QUERY = "如何取消推理？"
_MAX_TEXT_BYTES = 128 * 1024
_MAX_JSON_BYTES = 12 * _MAX_TEXT_BYTES + 1024
_MAX_DOCUMENTS = 200
_MAX_TITLE = 80
_SNIPPET_LENGTH = 240
_TOP_K = 10


def _text(fields, name, *, required=True, max_bytes=_MAX_TEXT_BYTES):
    text = fields.get(name, "")
    if not isinstance(text, str):
        raise ValueError("Enter text.")
    try:
        size = len(text.encode("utf-8"))
    except UnicodeError as error:
        raise ValueError("Enter valid UTF-8 text.") from error
    if size > max_bytes:
        raise ValueError("Each text input must be 128 KiB or smaller.")
    text = text.strip()
    if required and not text:
        raise ValueError("Fill in the required text.")
    return text


def _score(value):
    return float(np.clip(value, -1.0, 1.0))


def _chip():
    try:
        machine = Path("/sys/devices/soc0/machine").read_text(encoding="utf-8").strip()
    except OSError:
        return "Unknown chip"
    return machine.partition("_")[0] or "Unknown chip"


def _origin(api_base):
    parsed = urlparse(api_base)
    return f"{parsed.scheme}://{parsed.netloc}", parsed


def _health_ok(origin):
    try:
        with urllib.request.urlopen(f"{origin}/health", timeout=2) as resp:
            if resp.status == 200:
                data = json.loads(resp.read().decode("utf-8"))
                return data.get("status") == "ok"
    except (OSError, ValueError, urllib.error.URLError):
        return False
    return False


def _model_capabilities(api_base, api_key):
    url = api_base.rstrip("/") + "/edge_extension/model"
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {api_key}"})
    with urllib.request.urlopen(req, timeout=10) as resp:
        info = json.loads(resp.read().decode("utf-8"))
    return info["id"], info["capabilities"]


_DEFAULT_PNPU_MODEL = Path("models/targets/pnpu/Qwen3-Embedding-0.6B-Q8_0.pnpu")


@contextmanager
def _ensure_api_server(
    api_base,
    *,
    model_file=None,
    async_init=None,
    load_threads=None,
    timeout=120.0,
):
    """Reuse an already-running OpenAI API server, or start local openai/start.sh and stop it on exit."""
    origin, parsed = _origin(api_base)
    started = perf_counter()
    if _health_ok(origin):
        yield perf_counter() - started
        return

    if parsed.hostname not in ("127.0.0.1", "localhost", "::1"):
        raise RuntimeError(f"OpenAI API server at {api_base} is not reachable.")

    start_sh = Path(__file__).resolve().parents[1] / "openai" / "start.sh"
    port = parsed.port or 7861
    mf = model_file if model_file is not None else _DEFAULT_PNPU_MODEL
    cmd = [
        "sh", str(start_sh),
        "--host", "127.0.0.1",
        "--port", str(port),
        "--model-file", str(mf),
    ]
    if async_init is False:
        cmd.append("--no-async-init")
    elif async_init is True:
        cmd.append("--async-init")
    if load_threads is not None:
        cmd.extend(["--load-threads", str(load_threads)])
    proc = subprocess.Popen(cmd)
    try:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                raise RuntimeError(f"Local OpenAI API server exited early with code {proc.returncode}.")
            if _health_ok(origin):
                break
            time.sleep(0.25)
        else:
            raise RuntimeError(f"Timed out waiting for OpenAI API server at {origin}/health.")
        yield perf_counter() - started
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)


class Demo:
    def __init__(self, client, model_id, capabilities, load_s):
        self.client = client
        self.model_id = model_id
        self.capabilities = capabilities
        self.lock = Lock()
        self.chip = _chip()
        self.load_s = load_s

        # Match the acceptance probe's first query before indexing or serving requests.
        started = perf_counter()
        self._encode(_WARMUP_QUERY, prompt_name="query")
        self.first_encode_ms = (perf_counter() - started) * 1000.0

        started = perf_counter()
        self.documents = tuple({"title": title, "text": text} for title, text in DOCUMENTS)
        self.vectors, _ = self._encode([document["text"] for document in self.documents])
        self.index_s = perf_counter() - started

    def _encode(self, texts, *, prompt_name=None):
        single = isinstance(texts, str)
        extra_body = {"timings": True}
        if prompt_name is not None:
            extra_body["prompt_name"] = prompt_name
        started = perf_counter()
        try:
            resp = self.client.embeddings.create(
                model=self.model_id,
                input=texts,
                extra_body=extra_body,
            )
        except BadRequestError as error:
            msg = getattr(error, "message", None) or str(error)
            raise ValueError(msg) from error
        except APIError as error:
            raise RuntimeError(str(error)) from error
        elapsed_ms = (perf_counter() - started) * 1000.0
        timings = getattr(resp, "timings", None) or {}
        encode_ms = timings.get("encode_ms") if isinstance(timings, dict) else None
        token_count = resp.usage.prompt_tokens if resp.usage else 0
        arr = np.asarray([row.embedding for row in resp.data], dtype=np.float32)
        vectors = arr[0] if single else arr
        return vectors, {
            "encode_ms": float(encode_ms) if encode_ms is not None else elapsed_ms,
            "input_tokens": int(token_count),
        }

    def _index_stats(self):
        count = len(self.documents)
        return {
            "count": count, "limit": _MAX_DOCUMENTS, "total_s": self.index_s,
            "average_ms": self.index_s * 1000 / count,
        }

    def library(self):
        dim = self.capabilities.get("dimensions") or self.capabilities.get("embedding_dim")
        return {
            "chip": self.chip, "load_s": self.load_s, "first_encode_ms": self.first_encode_ms,
            "embedding_dim": dim,
            "max_input_tokens": self.capabilities["max_input_tokens"],
            "documents": self.documents, "index": self._index_stats(),
        }

    def similarity(self, fields):
        first, second = _text(fields, "first"), _text(fields, "second")
        vectors, encoding = self._encode([first, second])
        return {"score": _score(vectors[0] @ vectors[1]), "encoding": encoding}

    def search(self, fields):
        query, encoding = self._encode(_text(fields, "query"), prompt_name="query")
        scores = self.vectors @ query
        best = np.argsort(-scores, kind="stable")[:_TOP_K]
        results = []
        for index in best:
            document = self.documents[index]
            text = document["text"]
            snippet = text[:_SNIPPET_LENGTH] + ("…" if len(text) > _SNIPPET_LENGTH else "")
            results.append({"title": document["title"], "snippet": snippet, "score": _score(scores[index])})
        return {"results": results, "encoding": encoding, "index": self._index_stats()}

    def add_document(self, fields):
        if len(self.documents) >= _MAX_DOCUMENTS:
            raise ValueError("The document library is full (200 documents).")
        text = _text(fields, "text")
        title = _text(fields, "title", required=False)
        if len(title) > _MAX_TITLE:
            raise ValueError("The document title must be 80 characters or fewer.")
        document = {"title": title or text.split("\n", 1)[0][:_MAX_TITLE], "text": text}
        output, encoding = self._encode([text])
        started = perf_counter()
        vectors = np.concatenate((self.vectors, output))
        self.documents += (document,)
        self.vectors = vectors
        self.index_s += encoding["encode_ms"] / 1000 + perf_counter() - started
        return {"document": document, "encoding": encoding, "index": self._index_stats()}


class SearchServer(ThreadingHTTPServer):
    def __init__(self, address, handler):
        self._requests = Condition()
        self._active_requests = 0
        self._stopping = False
        super().__init__(address, handler)

    @contextmanager
    def inference_request(self):
        with self._requests:
            admitted = not self._stopping
            if admitted:
                self._active_requests += 1
        try:
            yield admitted
        finally:
            if admitted:
                with self._requests:
                    self._active_requests -= 1
                    self._requests.notify_all()

    def server_close(self):
        with self._requests:
            self._stopping = True
        super().server_close()
        with self._requests:
            self._requests.wait_for(lambda: self._active_requests == 0)


class SearchHandler(BaseHTTPRequestHandler):
    timeout = 10

    def __init__(self, *args, demo):
        self.demo = demo
        super().__init__(*args)

    def _reply(self, body, content_type, status=HTTPStatus.OK):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'",
        )
        self.end_headers()
        self.wfile.write(body)

    def _json(self, data, status=HTTPStatus.OK):
        self._reply(json.dumps(data, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8", status)

    def do_GET(self):
        if self.path == "/api/library":
            with self.demo.lock:
                data = self.demo.library()
            self._json(data)
        elif self.path in _ASSETS:
            filename, content_type = _ASSETS[self.path]
            self._reply((_STATIC / filename).read_bytes(), content_type)
        else:
            self.send_error(HTTPStatus.NOT_FOUND)

    def do_POST(self):
        actions = {
            "/api/similarity": self.demo.similarity,
            "/api/search": self.demo.search,
            "/api/documents": self.demo.add_document,
        }
        action = actions.get(self.path)
        if action is None:
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        origin = self.headers.get("Origin")
        if origin and origin != f"http://{self.headers.get('Host')}":
            self._json({"error": "Submit the request from the demo page."}, HTTPStatus.FORBIDDEN)
            return
        try:
            if self.headers.get_content_type() != "application/json":
                raise ValueError
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= _MAX_JSON_BYTES:
                raise ValueError
            fields = json.loads(self.rfile.read(size).decode("utf-8"))
            if not isinstance(fields, dict):
                raise ValueError
        except (ValueError, RecursionError):
            self._json({"error": "The request format is invalid or the input is too long."}, HTTPStatus.BAD_REQUEST)
            return

        with self.server.inference_request() as admitted:
            if not admitted:
                self._json({"error": "The demo is shutting down."}, HTTPStatus.SERVICE_UNAVAILABLE)
                return
            try:
                with self.demo.lock:
                    data = action(fields)
            except ValueError as error:
                self._json({"error": str(error)}, HTTPStatus.BAD_REQUEST)
            except (OSError, RuntimeError) as error:
                print(f"Encoding failed: {error}", file=sys.stderr)
                self._json({"error": "Encoding failed. Check the server log."}, HTTPStatus.SERVICE_UNAVAILABLE)
            else:
                self._json(data)


def _interrupt(_signum, _frame):
    raise KeyboardInterrupt


def main():
    parser = argparse.ArgumentParser(description="Run the Qwen3 Embedding Web Demo (via OpenAI API).")
    parser.add_argument("--host", default="127.0.0.1", help="address to listen on")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--model-file", type=Path, default=None,
                        help=f"path to encrypted .pnpu model file (default: {_DEFAULT_PNPU_MODEL})")
    parser.add_argument("--load-threads", type=int, default=None, help="PNPU loading threads")
    async_group = parser.add_mutually_exclusive_group()
    async_group.add_argument("--async-init", dest="async_init", action="store_true", default=None)
    async_group.add_argument("--no-async-init", dest="async_init", action="store_false")
    parser.add_argument("--api-base", default=os.environ.get("OPENAI_BASE_URL", _DEFAULT_API_BASE),
                        help=f"OpenAI API base URL (default: {_DEFAULT_API_BASE})")
    parser.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", "local"))
    parser.add_argument("--model-id", help="model id to request (default: the one the API server reports)")
    args = parser.parse_args()

    with ExitStack() as stack:
        load_s = stack.enter_context(
            _ensure_api_server(
                args.api_base,
                model_file=args.model_file,
                async_init=args.async_init,
                load_threads=args.load_threads,
            )
        )
        served_id, capabilities = _model_capabilities(args.api_base, args.api_key)
        client = OpenAI(base_url=args.api_base, api_key=args.api_key)
        demo = Demo(client, args.model_id or served_id, capabilities, load_s)
        handler = partial(SearchHandler, demo=demo)
        server = stack.enter_context(SearchServer((args.host, args.port), handler))
        previous = signal.signal(signal.SIGTERM, _interrupt)
        print(f"Embedding demo is listening at http://{args.host}:{server.server_port}/ (API: {args.api_base})",
              flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            signal.signal(signal.SIGTERM, previous)


if __name__ == "__main__":
    main()
