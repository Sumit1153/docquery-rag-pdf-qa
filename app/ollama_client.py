"""Local embeddings and answers with Ollama. No API key; text stays on this computer."""
from collections.abc import Sequence
import json
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from .config import Settings
from .llm import ModelError, answer_prompt


class OllamaService:
    def __init__(self, settings: Settings):
        self.settings = settings

    def _request(self, path: str, body: dict | None = None, *, timeout: int = 600) -> dict:
        request = Request(
            self.settings.ollama_url.rstrip("/") + path,
            data=json.dumps(body).encode() if body is not None else None,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urlopen(request, timeout=timeout) as response:
                return json.loads(response.read())
        except HTTPError as exc:
            if exc.code == 404 and body:
                raise ModelError(f"Model not found. Run: ollama pull {body['model']}") from exc
            raise ModelError(f"Ollama returned an error ({exc.code}).") from exc
        except (URLError, TimeoutError, OSError) as exc:
            raise ModelError("Could not reach Ollama. Start the Ollama app and try again.") from exc
        except json.JSONDecodeError as exc:
            raise ModelError("Ollama returned an unreadable reply.") from exc

    def check_ready(self) -> None:
        """Raise ModelError if Ollama is off or a needed model is not downloaded."""
        installed = {m.get("name", "") for m in self._request("/api/tags", timeout=4).get("models") or []}
        for name in (self.settings.ollama_model, self.settings.ollama_embedding_model):
            if (name if ":" in name else name + ":latest") not in installed:
                raise ModelError(f"Run: ollama pull {name}")

    def embed(self, texts: Sequence[str], *, task_type: str) -> list[list[float]]:
        if not texts:
            return []
        inputs = list(texts)
        if self.settings.ollama_embedding_model.startswith("nomic-embed-text"):
            # nomic-embed-text was trained with a different prefix for queries and documents.
            prefix = "search_query: " if task_type == "RETRIEVAL_QUERY" else "search_document: "
            inputs = [prefix + text for text in inputs]
        vectors: list[list[float]] = []
        for first in range(0, len(inputs), 12):
            batch = inputs[first:first + 12]
            reply = self._request("/api/embed", {"model": self.settings.ollama_embedding_model, "input": batch})
            current = reply.get("embeddings") or []
            if len(current) != len(batch) or any(len(v) != self.settings.embedding_dimensions for v in current):
                raise ModelError("Unexpected embedding count or size. Check OLLAMA_EMBEDDING_DIMENSIONS.")
            vectors.extend(current)
        return vectors

    def answer(self, question: str, matches: list[dict]) -> str:
        return self.generate(answer_prompt(question, matches), temperature=0.1)

    def generate(self, prompt: str, *, temperature: float = 0.0, json_mode: bool = False) -> str:
        body = {
            "model": self.settings.ollama_model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "options": {"temperature": temperature, "num_ctx": 4096},
        }
        if json_mode:
            body["format"] = "json"
        text = ((self._request("/api/chat", body).get("message") or {}).get("content") or "").strip()
        if not text:
            raise ModelError("Ollama returned an empty answer.")
        return text
