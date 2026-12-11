"""A stand-in for a model server, to try the scripts end to end without a model (use it with the made-up demo data).
It answers every chat-completions request with a random answer that fits the JSON schema of the request.
The agreement numbers you get with it are chance level by construction.

  python servers/mock_server.py [port]        # default 8083, the port the scripts use for the main model
"""
import hashlib
import json
import random
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def fill(schema, rng):
    if "enum" in schema:
        return rng.choice(schema["enum"])
    t = schema.get("type")
    if t == "object":
        return {k: fill(schema["properties"][k], rng) for k in schema.get("required", schema.get("properties", {}))}
    if t == "array":
        return []
    if t == "boolean":
        return rng.random() < 0.5
    return "mock answer"


class Handler(BaseHTTPRequestHandler):
    def reply(self, body):
        data = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self.reply({"status": "ok"})

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path.endswith("/embeddings"):
            texts = req["input"] if isinstance(req["input"], list) else [req["input"]]
            out = []
            for i, t in enumerate(texts):
                rng = random.Random(hashlib.sha256(t.encode()).hexdigest())
                out.append({"index": i, "embedding": [rng.uniform(-1, 1) for _ in range(32)]})
            return self.reply({"data": out})
        text = json.dumps(req["messages"])
        rng = random.Random(hashlib.sha256(text.encode()).hexdigest())
        answer = fill(req["response_format"]["json_schema"]["schema"], rng)
        self.reply({"choices": [{"message": {"role": "assistant", "content": json.dumps(answer)}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": len(text) // 4, "completion_tokens": 20}})

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8083
    print(f"mock model server on http://127.0.0.1:{port}/v1/chat/completions (Ctrl-C stops it)")
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
