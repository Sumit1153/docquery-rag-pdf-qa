"""Runs the Ollama client against a small fake server, so Ollama is not needed."""
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from threading import Thread
import pytest
from app.config import Settings
from app.llm import ModelError, create_model, setup_problem
from app.service import DocQuery


@pytest.fixture
def server():
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def reply(self, data, code=200):
            self.send_response(code)
            self.end_headers()
            self.wfile.write(json.dumps(data).encode())

        def do_GET(self):
            self.reply({"models": [{"name": "llama3.2:3b"}, {"name": "nomic-embed-text:latest"}]})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append((self.path, body))
            if body["model"] == "missing":
                return self.reply({"error": "model not found"}, 404)
            if self.path == "/api/embed":
                return self.reply({"embeddings": [[0.1] * 768 for _ in body["input"]]})
            prompt = body["messages"][0]["content"]
            text = ('{"relevant": [1]}' if prompt.startswith("Decide which") else
                    '{"supported": true, "useful": true}' if prompt.startswith("Check the") else "Three days [1].")
            self.reply({"message": {"role": "assistant", "content": text}})

        def log_message(self, *args):
            pass

    httpd = HTTPServer(("127.0.0.1", 0), Handler)
    Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_port}", seen
    httpd.shutdown()
    httpd.server_close()


@pytest.fixture
def local(server):
    return Settings(model_provider="ollama", ollama_url=server[0], embedding_dimensions=768, self_rag=True)


def test_full_question_flow(server, local, fake_repo, sample_pdf):
    service = DocQuery(local, fake_repo, create_model(local))
    service.ingest("book.pdf", sample_pdf)
    result = service.ask("How many remote days?")
    assert result["answer"] == "Three days [1]." and len(result["sources"]) == 1
    embeds = [b["input"][0] for p, b in server[1] if p == "/api/embed"]
    assert embeds[0].startswith("search_document: ") and embeds[-1] == "search_query: How many remote days?"
    assert [b.get("format") for p, b in server[1] if p == "/api/chat"] == ["json", None, "json"]


def test_ready_when_both_models_are_installed(local):
    assert setup_problem(local) == ""


def test_missing_model_says_what_to_run(local):
    assert setup_problem(replace(local, ollama_model="qwen3:8b")) == "Run: ollama pull qwen3:8b"
    with pytest.raises(ModelError, match="ollama pull missing"):
        create_model(replace(local, ollama_model="missing")).generate("hello")


def test_ollama_not_running(local):
    assert "Start the Ollama app" in setup_problem(replace(local, ollama_url="http://127.0.0.1:9"))


def test_wrong_vector_size(local):
    with pytest.raises(ModelError, match="Unexpected embedding"):
        create_model(replace(local, embedding_dimensions=1024)).embed(["a"], task_type="RETRIEVAL_QUERY")


def test_unknown_provider(local):
    assert "MODEL_PROVIDER" in setup_problem(replace(local, model_provider="abc"))
