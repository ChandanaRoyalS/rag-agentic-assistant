"""Small stand-ins for the Pinecone, OpenAI, Claude and LangSmith HTTP APIs.

The tests point the real ``pinecone``, ``openai``, ``anthropic`` and ``langsmith`` clients at
these servers on the loopback interface, so the real SDKs run offline. That checks two
things the project cannot check any other way without accounts: that every call the
project makes passes the SDK's own validation, and what the SDK then puts on the wire and
raises on errors.

They do not prove how the hosted services behave. The response shapes are read
from the SDKs' parsers (``pinecone`` 10.3 with API version 2026-07, ``openai``
3.49, ``anthropic`` 2.8, ``langsmith`` 0.14), and filtering, scoring and answering are simple
reimplementations. The live path still has to be confirmed by a real run.
"""

from __future__ import annotations

import email
import json
import math
import threading
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from rag_assistant.embeddings import HashingEmbedder
from rag_assistant.ingestion.chunking import count_tokens
from rag_assistant.llm import ExtractiveModel, Message


def _multipart_fields(content_type: str, raw: bytes) -> dict[str, Any]:
    """The named parts of a multipart form body, each parsed as JSON where it is JSON."""
    message = email.message_from_bytes(
        b"MIME-Version: 1.0\r\nContent-Type: " + content_type.encode() + b"\r\n\r\n" + raw
    )
    fields: dict[str, Any] = {}
    for part in message.walk():
        name = part.get_param("name", header="content-disposition")
        if not isinstance(name, str):
            continue
        payload = part.get_payload(decode=True)
        text = payload.decode("utf-8") if isinstance(payload, bytes) else ""
        try:
            fields[name] = json.loads(text)
        except json.JSONDecodeError:
            fields[name] = text
    return {"multipart": fields}


class _JsonServer:
    """A JSON-over-HTTP server on a free loopback port, with a log of what it received."""

    def __init__(self) -> None:
        self.requests: list[tuple[str, str, Any]] = []  # (method, path, body)
        self.headers: list[dict[str, str]] = []
        self._lock = threading.Lock()
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), self._handler())
        self._thread = threading.Thread(
            target=self._server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
        )
        self._thread.start()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self._server.server_address[1]}"

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5)

    def calls(self, suffix: str) -> list[Any]:
        """Bodies of the requests whose path ends with ``suffix``."""
        return [body for _, path, body in self.requests if path.endswith(suffix)]

    def handle(self, method: str, path: str, body: Any) -> tuple[int, Any, dict[str, str]]:
        raise NotImplementedError

    def _handler(self) -> type[BaseHTTPRequestHandler]:
        simulator = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:
                pass  # keep test output quiet

            def _respond(self, method: str) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length) if length else b""
                kind = self.headers.get("Content-Type") or ""
                if kind.startswith("multipart/form-data"):
                    body: Any = _multipart_fields(kind, raw)
                else:
                    body = json.loads(raw) if raw else None
                with simulator._lock:
                    simulator.requests.append((method, self.path, body))
                    simulator.headers.append({k.lower(): v for k, v in self.headers.items()})
                    status, payload, extra = simulator.handle(method, self.path, body)
                data = json.dumps(payload).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                for name, value in extra.items():
                    self.send_header(name, value)
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self) -> None:
                self._respond("GET")

            def do_POST(self) -> None:
                self._respond("POST")

        return Handler


class OpenAISimulator(_JsonServer):
    """Answers ``POST /v1/embeddings`` with deterministic vectors.

    ``failures`` is a list of ``(status, headers, error code)`` returned, in order,
    before requests start succeeding.
    """

    def __init__(self, dimension: int = 1536) -> None:
        super().__init__()
        self.dimension = dimension
        self.failures: list[tuple[int, dict[str, str], str]] = []

    @property
    def base_url(self) -> str:
        return f"{self.url}/v1"

    def handle(self, method: str, path: str, body: Any) -> tuple[int, Any, dict[str, str]]:
        if method != "POST" or path != "/v1/embeddings":
            return 404, {"error": {"message": "not found", "type": "invalid_request_error"}}, {}
        if self.failures:
            status, headers, code = self.failures.pop(0)
            error = {"message": f"simulated {status}", "type": "error", "code": code}
            return status, {"error": error}, headers
        texts = [body["input"]] if isinstance(body["input"], str) else body["input"]
        embedder = HashingEmbedder(body.get("dimensions") or self.dimension)
        tokens = sum(count_tokens(text) for text in texts)
        payload = {
            "object": "list",
            "model": body["model"],
            "data": [
                {"object": "embedding", "index": i, "embedding": vector}
                for i, vector in enumerate(embedder.embed_documents(texts))
            ],
            "usage": {"prompt_tokens": tokens, "total_tokens": tokens},
        }
        return 200, payload, {}


def _matches(document: dict[str, Any], condition: dict[str, Any] | None) -> bool:
    if not condition:
        return True
    for key, wanted in condition.items():
        if key == "$and":
            if not all(_matches(document, clause) for clause in wanted):
                return False
        elif isinstance(wanted, dict):
            for operator, value in wanted.items():
                if operator == "$eq":
                    if document.get(key) != value:
                        return False
                elif operator == "$in":
                    if document.get(key) not in value:
                        return False
                else:
                    raise ValueError(f"operator {operator} is not simulated")
        elif document.get(key) != wanted:
            return False
    return True


def _cosine(a: list[float], b: list[float]) -> float:
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    return (
        sum(x * y for x, y in zip(a, b, strict=True)) / (norm_a * norm_b)
        if norm_a and norm_b
        else 0.0
    )


class ClaudeSimulator(_JsonServer):
    """Answers ``POST /v1/messages`` the way the Claude API does for a text request.

    By default the reply is whatever the offline model would say, preceded by a
    thinking block, as a model with adaptive thinking returns. ``replies`` queues
    scripted replies as ``(text, stop_reason)``; ``failures`` queues errors as
    ``(status, headers, error type)`` returned before requests start succeeding.
    """

    def __init__(self) -> None:
        super().__init__()
        self.replies: list[tuple[str, str]] = []
        self.failures: list[tuple[int, dict[str, str], str]] = []
        # Scripted replies as lists of content blocks, for conversations with tools:
        # {"type": "text", ...} and {"type": "tool_use", "id", "name", "input"} blocks.
        self.turns: list[list[dict[str, Any]]] = []
        # A function from the request body to the reply text, for callers whose requests
        # arrive in no fixed order (a judge scoring many samples at once).
        self.responder: Callable[[Any], str] | None = None

    def handle(self, method: str, path: str, body: Any) -> tuple[int, Any, dict[str, str]]:
        def error(status: int, kind: str, message: str) -> tuple[int, Any, dict[str, str]]:
            return status, {"type": "error", "error": {"type": kind, "message": message}}, {}

        if method != "POST" or path != "/v1/messages":
            return error(404, "not_found_error", "not found")
        if self.failures:
            status, headers, kind = self.failures.pop(0)
            payload = {"type": "error", "error": {"type": kind, "message": f"simulated {status}"}}
            return status, payload, headers
        for sampling in ("temperature", "top_p", "top_k"):
            if sampling in body:  # this model rejects non-default sampling parameters
                return error(400, "invalid_request_error", f"{sampling} is not supported")
        if not isinstance(body.get("max_tokens"), int) or not body.get("messages"):
            return error(400, "invalid_request_error", "max_tokens and messages are required")

        problem = _tool_use_problem(body)
        if problem:
            return error(400, "invalid_request_error", problem)
        if self.turns:
            blocks = self.turns.pop(0)
            calls_tool = any(block["type"] == "tool_use" for block in blocks)
            return (
                200,
                {
                    "id": "msg_simulated",
                    "type": "message",
                    "role": "assistant",
                    "model": body["model"],
                    "content": [
                        {"type": "thinking", "thinking": "(private reasoning)", "signature": "sig"},
                        *blocks,
                    ],
                    "stop_reason": "tool_use" if calls_tool else "end_turn",
                    "stop_sequence": None,
                    "usage": {"input_tokens": 100, "output_tokens": 20},
                },
                {},
            )

        system = body.get("system", "")
        messages = [Message(turn["role"], turn["content"]) for turn in body["messages"]]
        if self.responder is not None:
            self.replies.append((self.responder(body), "end_turn"))
        if self.replies:
            text, stop_reason = self.replies.pop(0)
        else:
            text, stop_reason = ExtractiveModel().complete(system, messages).text, "end_turn"
        prompt = system + "".join(message.content for message in messages)
        return (
            200,
            {
                "id": "msg_simulated",
                "type": "message",
                "role": "assistant",
                "model": body["model"],
                "content": [
                    {"type": "thinking", "thinking": "(private reasoning)", "signature": "sig"},
                    {"type": "text", "text": text},
                ],
                "stop_reason": stop_reason,
                "stop_sequence": None,
                "usage": {
                    "input_tokens": count_tokens(prompt),
                    "output_tokens": count_tokens(text),
                },
            },
            {},
        )


def _tool_use_problem(body: Any) -> str:
    """What the Claude API would reject in a request that involves tools, or ``""``."""
    for tool in body.get("tools", []):
        schema = tool.get("input_schema")
        if not tool.get("name") or not isinstance(schema, dict) or schema.get("type") != "object":
            return "tools: each tool needs a name and an object input_schema"
    turns = body["messages"]
    for index, turn in enumerate(turns):
        content = turn["content"]
        if turn["role"] != "assistant" or not isinstance(content, list):
            continue
        asked = [block["id"] for block in content if block.get("type") == "tool_use"]
        if not asked:
            continue
        if content[0].get("type") != "thinking" or not content[0].get("signature"):
            return "a turn with tool_use must be sent back with its thinking block unchanged"
        following = turns[index + 1] if index + 1 < len(turns) else {"role": "", "content": []}
        answered = (
            [
                block.get("tool_use_id")
                for block in following["content"]
                if isinstance(block, dict) and block.get("type") == "tool_result"
            ]
            if following["role"] == "user" and isinstance(following["content"], list)
            else []
        )
        if sorted(asked) != sorted(answered):
            return "tool_use ids were found without tool_result blocks immediately after"
    return ""


class LangSmithSimulator(_JsonServer):
    """Receives traces the way the LangSmith API does, and keeps what it was sent.

    By default it tells the client to use the JSON batch endpoint. With ``multipart``
    set it tells the client to use the multipart endpoint, as the hosted service
    does, where a run's inputs, outputs and events travel as parts of their own.
    Either way each run arrives as a "post" when it starts and a "patch" when it
    ends; :meth:`runs` merges them.
    """

    def __init__(self) -> None:
        super().__init__()
        self.reject_api_key = False
        self.multipart = False

    def handle(self, method: str, path: str, body: Any) -> tuple[int, Any, dict[str, str]]:
        route = path.split("?")[0]
        if method == "GET" and route == "/info":
            return (
                200,
                {
                    "version": "0.12.0",
                    "batch_ingest_config": {
                        "use_multipart_endpoint": self.multipart,
                        "size_limit": 100,
                        "size_limit_bytes": 20_971_520,
                        "scale_up_nthreads_limit": 4,
                        "scale_up_qsize_trigger": 1000,
                        "scale_down_nempty_trigger": 4,
                    },
                },
                {},
            )
        if self.reject_api_key:
            return 401, {"detail": "Invalid token"}, {}
        if method == "POST" and route == "/runs/batch" and not self.multipart:
            return 200, {}, {}
        if method == "POST" and route == "/runs/multipart" and self.multipart:
            return 202, {}, {}
        return 404, {"detail": "not found"}, {}

    def runs(self) -> list[dict[str, Any]]:
        """Every run received, start and end merged, in the order they started."""
        merged: dict[str, dict[str, Any]] = {}

        def merge(run_id: str, fields: dict[str, Any]) -> None:
            known = merged.setdefault(run_id, {})
            known.update({key: value for key, value in fields.items() if value is not None})

        for _, path, body in list(self.requests):
            if not isinstance(body, dict):
                continue
            if path.startswith("/runs/batch"):
                for kind in ("post", "patch"):
                    for run in body.get(kind, []):
                        merge(run["id"], run)
            elif path.startswith("/runs/multipart"):
                # Parts are named post.<id>, patch.<id> and post.<id>.<field>.
                for name, value in body["multipart"].items():
                    _, run_id, *field = name.split(".")
                    merge(run_id, {field[0]: value} if field else value)
        return list(merged.values())

    def named(self, name: str) -> list[dict[str, Any]]:
        return [run for run in self.runs() if run.get("name") == name]


class PineconeSimulator(_JsonServer):
    """Holds the simulated account: its indexes and their documents."""

    def __init__(self) -> None:
        super().__init__()
        self.indexes: dict[str, dict[str, Any]] = {}
        self.documents: dict[str, dict[str, dict[str, Any]]] = {}  # namespace -> id -> document
        self.reject_api_key = False
        self.unknown_namespace_is_404 = False  # answer reads of an unwritten namespace with 404
        # Hosted embeddings: (status, headers) returned, in order, before requests succeed.
        self.embed_failures: list[tuple[int, dict[str, str]]] = []
        self.embed_dimension = 1024
        self.stats_lag = 0  # how many statistics calls still report the previous counts
        self._reported: dict[str, int] = {}

    def add_index(self, name: str, fields: dict[str, Any]) -> None:
        self.indexes[name] = {
            "schema": {"fields": fields},
            "deployment": {"deployment_type": "managed", "cloud": "aws", "region": "us-east-1"},
        }

    # -- request handling --------------------------------------------------- #

    def _index_json(self, name: str) -> dict[str, Any]:
        index = self.indexes[name]
        return {
            "name": name,
            "host": self.url,
            "schema": index["schema"],
            "deployment": index["deployment"],
            "status": {"ready": True, "state": "Ready"},
            "deletion_protection": "disabled",
        }

    def _dimension(self) -> int | None:
        for index in self.indexes.values():
            for field in index["schema"]["fields"].values():
                if field.get("type") == "dense_vector":
                    return int(field["dimension"])
        return None

    def handle(self, method: str, path: str, body: Any) -> tuple[int, Any, dict[str, str]]:
        if method == "POST" and path == "/embed" and not self.reject_api_key:
            return self._embed(body)
        status, payload = self._route(method, path, body)
        return status, payload, {}

    def _embed(self, body: Any) -> tuple[int, Any, dict[str, str]]:
        """Hosted embeddings, with the documented limits of llama-text-embed-v2."""

        def refuse(status: int, message: str) -> tuple[int, Any, dict[str, str]]:
            error = {"code": "INVALID_ARGUMENT", "message": message}
            return status, {"error": error, "status": status}, {}

        if self.embed_failures:
            status, headers = self.embed_failures.pop(0)
            return (
                status,
                {"error": {"code": "ERROR", "message": "simulated"}, "status": status},
                headers,
            )
        if body["model"] not in {"llama-text-embed-v2", "multilingual-e5-large"}:
            return refuse(404, f"model {body['model']} not found")
        texts = [item["text"] for item in body["inputs"]]
        parameters = body.get("parameters") or {}
        if parameters.get("input_type") not in {"passage", "query"}:
            return refuse(400, "input_type must be passage or query")
        if len(texts) > 96:
            return refuse(400, "at most 96 inputs per request")
        if parameters.get("truncate") == "NONE" and any(count_tokens(t) > 2048 for t in texts):
            return refuse(400, "input exceeds 2048 tokens")
        embedder = HashingEmbedder(parameters.get("dimension") or self.embed_dimension)
        payload = {
            "model": body["model"],
            "vector_type": "dense",
            "data": [
                {"values": vector, "vector_type": "dense"}
                for vector in embedder.embed_documents(texts)
            ],
            "usage": {"total_tokens": sum(count_tokens(text) for text in texts)},
        }
        return 200, payload, {}

    def _route(self, method: str, path: str, body: Any) -> tuple[int, Any]:
        not_found = (404, {"error": {"code": "NOT_FOUND", "message": "not found"}, "status": 404})
        if self.reject_api_key:
            return 401, {"error": {"code": "UNAUTHENTICATED", "message": "bad key"}, "status": 401}
        parts = path.strip("/").split("/")

        if method == "GET" and parts[0] == "indexes" and len(parts) == 2:
            return (200, self._index_json(parts[1])) if parts[1] in self.indexes else not_found
        if method == "POST" and path == "/indexes":
            self.indexes[body["name"]] = {
                "schema": body["schema"],
                "deployment": body["deployment"],
            }
            return 201, self._index_json(body["name"])
        if method == "POST" and path == "/describe_index_stats":
            counts = {name: len(docs) for name, docs in self.documents.items() if docs}
            if self.stats_lag > 0:
                self.stats_lag -= 1
                counts = dict(self._reported)
            else:
                self._reported = dict(counts)
            return 200, {
                "namespaces": {name: {"vectorCount": n} for name, n in counts.items()},
                "dimension": self._dimension(),
                "indexFullness": 0.0,
                "totalVectorCount": sum(counts.values()),
            }
        if (
            method != "POST"
            or len(parts) != 4
            or parts[0] != "namespaces"
            or parts[2] != "documents"
        ):
            return not_found

        namespace, operation = parts[1], parts[3]
        if (
            self.unknown_namespace_is_404
            and operation != "upsert"
            and namespace not in self.documents
        ):
            return not_found
        stored = self.documents.setdefault(namespace, {})
        usage = {"read_units": 1}
        if operation == "upsert":
            dimension = self._dimension()
            for document in body["documents"]:
                vector = document.get("embedding")
                if not isinstance(vector, list) or len(vector) != dimension:
                    message = f"document {document.get('_id')} needs an embedding of {dimension}"
                    return 400, {
                        "error": {"code": "INVALID_ARGUMENT", "message": message},
                        "status": 400,
                    }
            for document in body["documents"]:
                stored[document["_id"]] = document
            return 200, {"upserted_count": len(body["documents"])}
        if operation == "list":
            ids = sorted(stored)
            start = int(body.get("pagination_token") or 0)
            limit = int(body.get("limit") or 100)
            page: dict[str, Any] = {
                "documents": [{"_id": record_id} for record_id in ids[start : start + limit]],
                "namespace": namespace,
                "usage": usage,
            }
            if start + limit < len(ids):
                page["pagination"] = {"next": str(start + limit)}
            return 200, page
        if operation == "fetch":
            include = body.get("include_fields")
            found = {}
            for record_id in body.get("ids") or []:
                if record_id in stored:
                    document = stored[record_id]
                    fields = (
                        document
                        if not include or include == ["*"]
                        else {k: v for k, v in document.items() if k in include}
                    )
                    found[record_id] = {**fields, "_id": record_id}
            return 200, {"documents": found, "namespace": namespace, "usage": usage}
        if operation == "delete":
            if body.get("delete_all"):
                stored.clear()
            for record_id in body.get("ids") or []:
                stored.pop(record_id, None)
            return 200, {}
        if operation == "search":
            clause = body["score_by"][0]
            ranked = sorted(
                (
                    (_cosine(document[clause["field"]], clause["values"]), record_id)
                    for record_id, document in stored.items()
                    if _matches(document, body.get("filter"))
                ),
                key=lambda item: (-item[0], item[1]),
            )[: body["top_k"]]
            include = body.get("include_fields") or []
            matches = []
            for score, record_id in ranked:
                document = stored[record_id]
                fields = (
                    document
                    if include == ["*"]
                    else {k: v for k, v in document.items() if k in include}
                )
                matches.append({**fields, "_id": record_id, "_score": score})
            return 200, {"matches": matches, "namespace": namespace, "usage": usage}
        return not_found
