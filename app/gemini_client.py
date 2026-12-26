"""Gemini embedding and answer generation. Requires a user-provided API key."""
from collections.abc import Sequence
from .config import Settings
from .llm import ModelError, answer_prompt


class GeminiError(ModelError):
    pass


class GeminiService:
    def __init__(self, settings: Settings):
        if not settings.gemini_api_key:
            raise GeminiError("Set GEMINI_API_KEY in .env before uploading or asking questions.")
        from google import genai
        self.client = genai.Client(api_key=settings.gemini_api_key)
        self.settings = settings

    def embed(self, texts: Sequence[str], *, task_type: str) -> list[list[float]]:
        if not texts:
            return []
        from google.genai import types
        vectors: list[list[float]] = []
        for first in range(0, len(texts), 12):
            batch = list(texts[first:first + 12])
            try:
                response = self.client.models.embed_content(
                    model=self.settings.embedding_model,
                    contents=batch,
                    config=types.EmbedContentConfig(
                        task_type=task_type,
                        output_dimensionality=self.settings.embedding_dimensions,
                    ),
                )
                current = [list(e.values or []) for e in (response.embeddings or [])]
            except Exception as exc:
                raise GeminiError("Gemini embedding request failed. Check your API key, quota, and model.") from exc
            if len(current) != len(batch) or any(len(v) != self.settings.embedding_dimensions for v in current):
                raise GeminiError("Unexpected embedding count or dimensions from Gemini.")
            vectors.extend(current)
        return vectors

    def answer(self, question: str, matches: list[dict]) -> str:
        return self.generate(answer_prompt(question, matches), temperature=0.1)

    def generate(self, prompt: str, *, temperature: float = 0.0, json_mode: bool = False) -> str:
        """One Gemini text call. Also used for the Self-RAG checks."""
        from google.genai import types
        try:
            response = self.client.models.generate_content(
                model=self.settings.generation_model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=temperature,
                    response_mime_type="application/json" if json_mode else None,
                ),
            )
            result = (response.text or "").strip()
        except Exception as exc:
            raise GeminiError("Gemini answer generation failed. Check your API key, quota, and model.") from exc
        if not result:
            raise GeminiError("Gemini returned an empty answer.")
        return result
